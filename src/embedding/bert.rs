//! BAAI/bge-small-zh-v1.5: four post-LN BERT layers and CLS pooling.
use super::{ModelTensors, QuantMatrixView, Result, TensorDType};
use crate::simd::{ActQuantBuf, axpy_f32, dot_f32, linear};
use std::borrow::Cow;

const H: usize = 512;
const I: usize = 2048;
const HEAD: usize = 64;
pub(super) const WORDS: &str = "embeddings.word_embeddings.weight";
const POS: &str = "embeddings.position_embeddings.weight";
const TYPE: &str = "embeddings.token_type_embeddings.weight";

const DENSE: [(&str, usize, usize); 6] = [
    ("attention.self.query", H, H),
    ("attention.self.key", H, H),
    ("attention.self.value", H, H),
    ("attention.output.dense", H, H),
    ("intermediate.dense", I, H),
    ("output.dense", H, I),
];
const NORMS: [&str; 2] = ["attention.output.LayerNorm", "output.LayerNorm"];

pub(super) fn shapes() -> Vec<(String, Vec<usize>)> {
    let mut shapes = vec![
        (WORDS.into(), vec![21128, H]),
        (POS.into(), vec![512, H]),
        (TYPE.into(), vec![2, H]),
    ];
    let mut norm = |p: &str| {
        for key in ["weight", "bias"] {
            shapes.push((format!("{p}.{key}"), vec![H]))
        }
    };
    norm("embeddings.LayerNorm");
    for i in 0..4 {
        for name in NORMS {
            norm(&format!("encoder.layer.{i}.{name}"));
        }
    }
    for i in 0..4 {
        for (name, n, k) in DENSE {
            let p = format!("encoder.layer.{i}.{name}");
            shapes.push((format!("{p}.weight"), vec![n, k]));
            shapes.push((format!("{p}.bias"), vec![n]));
        }
    }
    shapes
}

struct Norm<'a> {
    weight: Cow<'a, [f32]>,
    bias: Cow<'a, [f32]>,
}
impl<'a> Norm<'a> {
    fn load(t: &impl ModelTensors<'a>, p: &str) -> Result<Self> {
        Ok(Self {
            weight: t.norm(&format!("{p}.weight"), H)?,
            bias: t.norm(&format!("{p}.bias"), H)?,
        })
    }
    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(H) {
            let mean = row.iter().sum::<f32>() / H as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / H as f32;
            let inv = (var + 1e-12).sqrt().recip();
            for (i, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * self.weight[i] + self.bias[i];
            }
        }
    }
}

struct Dense<'a>(QuantMatrixView<'a>, Cow<'a, [f32]>);
impl Dense<'_> {
    fn run(&self, input: &[f32], scratch: &mut ActQuantBuf) -> Vec<f32> {
        let rows = input.len() / self.0.k;
        let mut out = vec![0.; rows * self.0.n];
        linear(input, rows, self.0, Some(&self.1), &mut out, scratch);
        out
    }
}
struct Layer<'a> {
    dense: Vec<Dense<'a>>,
    attention_norm: Norm<'a>,
    output_norm: Norm<'a>,
}
pub(super) struct Bert<'a> {
    words: (TensorDType, &'a [u8]),
    position: Cow<'a, [f32]>,
    types: Cow<'a, [f32]>,
    norm: Norm<'a>,
    layers: Vec<Layer<'a>>,
}

impl<'a> Bert<'a> {
    pub(super) fn load(t: &impl ModelTensors<'a>) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..4 {
            let prefix = format!("encoder.layer.{i}");
            let mut dense = Vec::new();
            for (name, n, k) in DENSE {
                let p = format!("{prefix}.{name}");
                dense.push(Dense(
                    t.matrix(&format!("{p}.weight"), n, k)?,
                    t.norm(&format!("{p}.bias"), n)?,
                ));
            }
            layers.push(Layer {
                dense,
                attention_norm: Norm::load(t, &format!("{prefix}.{}", NORMS[0]))?,
                output_norm: Norm::load(t, &format!("{prefix}.{}", NORMS[1]))?,
            });
        }
        Ok(Self {
            words: t.table(WORDS, 21128, H)?,
            position: t.floats(POS, &[512, H])?,
            types: t.floats(TYPE, &[2, H])?,
            norm: Norm::load(t, "embeddings.LayerNorm")?,
            layers,
        })
    }
    pub(super) fn cls(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let len = ids.len();
        let mut x = vec![0.; len * H];
        let (dtype, words) = self.words;
        for (pos, &id) in ids.iter().enumerate() {
            let start = id as usize * H;
            let row = &mut x[pos * H..][..H];
            if dtype == TensorDType::EmbQ8 {
                let scales: &[f32] = bytemuck::cast_slice(&words[21128 * H..]);
                for (i, v) in row.iter_mut().enumerate() {
                    *v = words[start + i] as i8 as f32 * scales[id as usize];
                }
            } else {
                row.copy_from_slice(&bytemuck::cast_slice::<_, f32>(words)[start..start + H]);
            }
            for (i, v) in row.iter_mut().enumerate() {
                *v += self.types[i] + self.position[pos * H + i];
            }
        }
        self.norm.apply(&mut x);
        let mut buf = ActQuantBuf::default();
        for l in &self.layers {
            let q = l.dense[0].run(&x, &mut buf);
            let k = l.dense[1].run(&x, &mut buf);
            let v = l.dense[2].run(&x, &mut buf);
            let mut context = vec![0.; len * H];
            let mut scores = vec![0.; len];
            for start in (0..len * H).step_by(HEAD) {
                let h = start % H;
                let query = &q[start..start + HEAD];
                for (i, s) in scores.iter_mut().enumerate() {
                    *s = dot_f32(query, &k[i * H + h..][..HEAD]) / 8.;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut scores {
                    *s = (*s - max).exp();
                }
                let sum = scores.iter().sum::<f32>();
                for (i, s) in scores.iter().enumerate() {
                    axpy_f32(
                        &mut context[start..start + HEAD],
                        &v[i * H + h..][..HEAD],
                        s / sum,
                    );
                }
            }
            axpy_f32(&mut x, &l.dense[3].run(&context, &mut buf), 1.);
            l.attention_norm.apply(&mut x);
            let mut mid = l.dense[4].run(&x, &mut buf);
            for v in &mut mid {
                *v *= 0.5 * (1. + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
            }
            axpy_f32(&mut x, &l.dense[5].run(&mid, &mut buf), 1.);
            l.output_norm.apply(&mut x);
        }
        x.truncate(H);
        Ok(x)
    }
}
