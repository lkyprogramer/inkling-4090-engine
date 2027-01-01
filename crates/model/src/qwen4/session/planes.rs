// SPDX-License-Identifier: Apache-2.0
//! Routed P1 scratch is reused across visits. Omit a copy only when every consumer
//! of that plane takes the IQ int8 kernel, including the unfused gate/up path.

use super::*;
use astral_core::settings;
use astral_kernels::ops::IqS8Policy;
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Plane {
    Keep(&'static str),
    Blocked(u32, GemvType, u32, u32),
    Omit,
}

impl Plane {
    pub(super) fn allocate(self, ctx: &Arc<Context>, k: u32, slots: u32) -> Result<QAct> {
        match self {
            Self::Omit => QAct::new(ctx, k, slots),
            _ => QAct::with_f16(ctx, k, slots),
        }
    }

    fn check(&mut self, layer: u32, m: Matrix, policy: IqS8Policy) {
        if *self == Self::Omit && !m.eligible(policy) {
            *self = Self::Blocked(layer, m.ty, m.n, m.k);
        }
    }
}

#[derive(Clone, Copy)]
struct Matrix {
    ty: GemvType,
    n: u32,
    k: u32,
}

impl Matrix {
    fn loaded(m: &GemvMatrix) -> Self {
        Self { ty: m.ty, n: m.n, k: m.k }
    }

    fn eligible(self, policy: IqS8Policy) -> bool {
        policy.eligible(self.ty, self.n, self.k)
    }

    fn report(self, policy: IqS8Policy) -> Value {
        json!({"type": format!("{:?}", self.ty), "n": self.n, "k": self.k, "iq_s8": self.eligible(policy)})
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct Planes {
    pub(super) qa: Plane,
    pub(super) qx: Plane,
}

fn requested() -> Result<String> {
    match settings::var("ASTRAL_Q4_IQ_NO_F16") {
        Ok(mode) => Ok(mode),
        Err(std::env::VarError::NotPresent) => Ok("off".into()),
        Err(_) => Err(bad("invalid ASTRAL_Q4_IQ_NO_F16".into())),
    }
}

impl Planes {
    fn select(mode: &str, iq: bool, norep: bool, looped: bool, tmax: usize, policy: IqS8Policy, layers: impl IntoIterator<Item = (u32, Matrix, Matrix)>) -> Result<Self> {
        use Plane::{Keep, Omit};
        let mut planes = match mode {
            "off" => return Ok(Self { qa: Keep("off"), qx: Keep("off") }),
            "qa" => Self { qa: Omit, qx: Keep("off") },
            "qx" => Self { qa: Keep("off"), qx: Omit },
            "both" => Self { qa: Omit, qx: Omit },
            _ => return Err(bad(format!("ASTRAL_Q4_IQ_NO_F16={mode}: want off, qa, qx or both"))),
        };
        let mut layers = layers.into_iter().peekable();
        let blocked = if !iq {
            Some("P1 IQ MMA disabled")
        } else if looped {
            Some("looped plan")
        } else if tmax <= 8 {
            Some("no P1 rows")
        } else if layers.peek().is_none() {
            Some("empty plan")
        } else {
            None
        };
        if let Some(reason) = blocked {
            return Ok(Self { qa: Keep(reason), qx: Keep(reason) });
        }
        if !norep && planes.qx == Omit {
            planes.qx = Keep("replicated input");
        }
        for (layer, gate_up, down) in layers {
            planes.qa.check(layer, down, policy);
            planes.qx.check(layer, gate_up, policy);
        }
        Ok(planes)
    }
}

pub(super) fn for_session(gemv: &Gemv, plan: &ExecutionPlan, w: &Weights, tmax: usize, looped: bool, norep: bool) -> Result<Planes> {
    let mode = requested()?;
    let layers = plan.visits.iter().map(|v| {
        let m = &w.layers[v.weight_layer as usize].moe;
        (v.weight_layer, Matrix::loaded(&m.gate_up), Matrix::loaded(&m.down))
    });
    let planes = Planes::select(&mode, gemv.p1_prefill().1 && gemv.iq_mma(), norep, looped, tmax, gemv.iq_s8_policy(), layers)?;
    if mode != "off" {
        eprintln!("qwen4 IQ prefill: requested={mode} tmax={tmax} norep={norep} qa.h={:?} qx.h={:?}", planes.qa, planes.qx);
    }
    Ok(planes)
}

impl P1Moe {
    /// Q8 and NVFP4 can change arithmetic when h is missing. Guard the consumer
    /// here, before HC Mix, without changing the generic GEMM fallback for other models.
    pub(super) fn check_consumers(&self, gemv: &Gemv, moe: &Moe, visit: usize) -> Result<()> {
        for (name, x, m) in [("qa/down", &self.qa, &moe.down), ("qx/gate_up", &self.qx, &moe.gate_up)] {
            if !x.has_f16() && !gemv.iq_s8_eligible(m) {
                return Err(bad(format!("visit {visit}: {name} has no f16 copy for {:?} N={} K={}", m.ty, m.n, m.k)));
            }
        }
        Ok(())
    }
}

/// Inspect only config and tensor headers. Report trunk eligibility before any optional
/// MTP attachment. This does not establish device dispatch, physical memory or speed.
pub fn inspect_iq_planes(dir: &Path, tmax: usize) -> Result<Value> {
    let g = settings::var_os("ASTRAL_Q4_EXPERTS_GGUF").map(Gguf::open).transpose()?;
    inspect_iq_planes_with(dir, tmax, g.as_ref(), IqS8Policy::from_settings())
}

fn inspect_iq_planes_with(dir: &Path, tmax: usize, g: Option<&Gguf>, policy: IqS8Policy) -> Result<Value> {
    if tmax == 0 || tmax > u32::MAX as usize {
        return Err(bad("invalid IQ inspection chunk".into()));
    }
    let sp = Qwen4Spec::from_file(dir.join("config.json"))?;
    let plan = ExecutionPlan::trunk(&sp, None).map_err(bad)?;
    let p1 = matches!(settings::var("ASTRAL_P1_PREFILL").as_deref(), Ok("moe" | "all"));
    let iq = p1 && !matches!(settings::var("ASTRAL_Q4_IQ_MMA").as_deref(), Ok("0"));
    let norep = p1 && matches!(settings::var("ASTRAL_Q4_MOE_NOREP").as_deref(), Ok("1")) && (iq || g.is_none());
    let (h, i) = (sp.hidden, sp.moe.inter);
    let gate_rows = i.checked_mul(2).ok_or_else(|| bad("gate/up width exceeds u32".into()))?;
    if p1 {
        let slots = (tmax as u32).checked_mul(sp.moe.top_k).ok_or_else(|| bad("routed slots exceed u32".into()))?;
        QAct::elements(i, slots)?;
        QAct::elements(h, if norep { tmax as u32 } else { slots })?;
    }
    let validated = g.map(|g| validate_experts_gguf(g, &sp, policy)).transpose()?;
    if validated.as_ref().is_some_and(|v| v.summary.has_base_fallback()) {
        check_nvfp4_alignment(&sp)?;
    }
    let table = validated.map(|v| v.table);
    let mut layers = Vec::new();
    let mut visits = Vec::new();
    for v in &plan.visits {
        let src = table.as_ref().map(|t| &t[v.weight_layer as usize]);
        let gu = src.and_then(|s| s.gate_up.as_ref()).map_or(GemvType::Nvfp4, |x| x.2);
        let d = src.and_then(|s| s.down.as_ref()).map_or(GemvType::Nvfp4, |x| x.1);
        let gate_up = Matrix { ty: gu, n: gate_rows, k: h };
        let down = Matrix { ty: d, n: h, k: i };
        visits.push(json!({"visit":v.visit, "layer":v.weight_layer, "gate_up":gate_up.report(policy), "down":down.report(policy)}));
        layers.push((v.weight_layer, gate_up, down));
    }
    let mode = requested()?;
    let planes = Planes::select(&mode, iq, norep, false, tmax, policy, layers)?;
    let describe = |plane, width: u64| {
        let bytes = if plane == Plane::Omit { 2 * tmax as u64 * width } else { 0 };
        json!({"present":p1 && plane != Plane::Omit, "decision": format!("{plane:?}"), "logical_bytes_omitted_per_full_visit":bytes})
    };
    Ok(json!({
        "scope":"trunk_before_mtp", "requested":mode, "tmax":tmax, "norep":norep, "p1_moe":p1, "iq_mma_p1":iq,
        "iq_s8":policy.s8, "t128":policy.t128, "raw":policy.raw, "lb":policy.lb,
        "qa":describe(planes.qa, u64::from(i) * u64::from(sp.moe.top_k)), "qx":describe(planes.qx, u64::from(h)), "visits":visits,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Plane::{Blocked, Keep, Omit};

    const IQ: IqS8Policy = IqS8Policy { s8: true, t128: true, raw: true, lb: true };
    const G: Matrix = Matrix { ty: GemvType::Iq3S, n: 1024, k: 2048 };
    const D: Matrix = Matrix { ty: GemvType::Iq2Xs, n: 2048, k: 512 };

    #[test]
    fn independent_requests_only_change_eligible_p1_layouts() -> Result<()> {
        let layers = [(0, G, D), (1, G, D)];
        for (mode, qa, qx) in [("off", false, false), ("qa", true, false), ("qx", false, true), ("both", true, true)] {
            for t in [1, 8, 9, 16, 17, 256, 1024, 2048, 4095, 4096] {
                for norep in [false, true] {
                    let p = Planes::select(mode, true, norep, false, t, IQ, layers)?;
                    assert_eq!((p.qa == Omit, p.qx == Omit), (qa && t > 8, qx && t > 8 && norep));
                }
            }
        }
        assert!(Planes::select("all", true, true, false, 4096, IQ, layers).is_err());
        Ok(())
    }

    #[test]
    fn first_consumer_requiring_f16_keeps_only_its_own_copy() -> Result<()> {
        let nv = Matrix { ty: GemvType::Nvfp4, ..D };
        let short = Matrix { k: 96, ..G };
        let select = |layers| Planes::select("both", true, true, false, 4096, IQ, layers);
        let down = Blocked(7, nv.ty, nv.n, nv.k);
        let gate = Blocked(2, short.ty, short.n, short.k);
        assert_eq!(select([(5, G, D), (7, G, nv), (8, G, D)])?, Planes { qa: down, qx: Omit });
        assert_eq!(select([(5, G, D), (2, short, D), (8, G, D)])?, Planes { qa: Omit, qx: gate });
        assert_eq!(select([(7, G, nv), (2, short, nv), (8, short, D)])?, Planes { qa: down, qx: gate });
        let no_lb = IqS8Policy { lb: false, ..IQ };
        let p = Planes::select("both", true, true, false, 4096, no_lb, [(1, G, D)])?;
        assert_eq!(p, Planes { qa: Blocked(1, D.ty, D.n, D.k), qx: Omit });
        Ok(())
    }

    #[test]
    fn unknown_or_unsupported_plans_keep_both_copies() -> Result<()> {
        for p in [
            Planes::select("both", false, true, false, 4096, IQ, [(0, G, D)])?,
            Planes::select("both", true, true, true, 4096, IQ, [(0, G, D)])?,
            Planes::select("both", true, true, false, 4096, IQ, [])?,
        ] {
            assert!(matches!((p.qa, p.qx), (Keep(_), Keep(_))));
        }
        let p = Planes::select("both", true, true, false, 4096, IqS8Policy { s8: false, ..IQ }, [(0, G, D)])?;
        assert!(matches!((p.qa, p.qx), (Blocked(..), Blocked(..))));
        Ok(())
    }

    #[test]
    fn inspect_iq_planes_enforces_q4k_policy_and_hybrid_alignment() -> Result<()> {
        use astral_loader::Value as GgufValue;
        use astral_quant::GgmlType::{Iq3S, Q4K};

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(std::env::temp_dir().join(format!("astral-iq-planes-q4k-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();

        let mut cfg = crate::qwen4::config::tests::release();
        cfg["text_config"]["layer_types"] = json!(["linear_attention"]);
        cfg["text_config"]["num_hidden_layers"] = json!(1);
        cfg["text_config"]["ple_layer_ids"] = json!([1]);
        cfg["text_config"]["hidden_size"] = json!(256);
        cfg["text_config"]["ple_embed_dim"] = json!(256);
        cfg["text_config"]["moe_intermediate_size"] = json!(256);
        cfg["text_config"]["num_experts"] = json!(1);
        cfg["text_config"]["num_experts_per_tok"] = json!(1);
        std::fs::write(dir.0.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let q4k_gguf = Gguf::converted(
            "q4k".into(),
            Default::default(),
            vec![
                ("blk.0.ffn_gate_exps.weight".into(), vec![256, 256, 1], Q4K),
                ("blk.0.ffn_up_exps.weight".into(), vec![256, 256, 1], Q4K),
                ("blk.0.ffn_down_exps.weight".into(), vec![256, 256, 1], Iq3S),
            ],
            Box::new(|_| Err(bad("headers only".into()))),
        )?;
        for missing in [IqS8Policy { s8: false, t128: true, raw: true, lb: true }, IqS8Policy { s8: true, t128: false, raw: true, lb: true }, IqS8Policy { s8: true, t128: true, raw: false, lb: true }]
        {
            let err = inspect_iq_planes_with(&dir.0, 128, Some(&q4k_gguf), missing).unwrap_err().to_string();
            assert!(err.contains(Q4K_POLICY_ERR), "{err}");
        }
        let report = inspect_iq_planes_with(&dir.0, 128, Some(&q4k_gguf), IQ)?;
        assert_eq!(report["visits"][0]["gate_up"]["type"], "Q4K");
        assert_eq!(report["visits"][0]["gate_up"]["iq_s8"], true);

        // Unaligned hybrid fallback is rejected.
        cfg["text_config"]["moe_intermediate_size"] = json!(528);
        std::fs::write(dir.0.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let hybrid = Gguf::converted(
            "hybrid".into(),
            [(BASE_EXPERTS.to_string(), GgufValue::Array(vec![GgufValue::Str("blk.0.ffn_down_exps.weight".into())]))].into_iter().collect(),
            vec![("blk.0.ffn_gate_exps.weight".into(), vec![256, 528, 1], Iq3S), ("blk.0.ffn_up_exps.weight".into(), vec![256, 528, 1], Iq3S)],
            Box::new(|_| Err(bad("headers only".into()))),
        )?;
        assert!(inspect_iq_planes_with(&dir.0, 128, Some(&hybrid), IQ).is_err());
        Ok(())
    }
}
