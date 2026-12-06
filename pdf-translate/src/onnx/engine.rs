use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;

use super::gemm::sgemm_nn;
use super::tensor::{
    Tensor, TensorData, binary_f32, binary_i64, broadcast_shape, broadcast_strides,
    compute_strides, norm_axis, numel_of,
};
use super::{OnnxModel, OnnxNode};

#[derive(Debug, Clone)]
enum ExecOp {
    Conv {
        dilations: [usize; 2],
        group: usize,
        pads: [usize; 4],
        strides: [usize; 2],
    },
    Silu,
    Sigmoid,
    Add,
    Sub,
    Mul,
    Div,
    Mod {
        fmod: bool,
    },
    Concat {
        axis: i64,
    },
    Split {
        axis: i64,
        num_outputs: usize,
    },
    Slice,
    MaxPool {
        kernel: [usize; 2],
        pads: [usize; 4],
        strides: [usize; 2],
        dilations: [usize; 2],
        ceil_mode: bool,
    },
    ResizeNearest,
    Shape {
        start: Option<i64>,
        end: Option<i64>,
    },
    Reshape {
        allowzero: bool,
    },
    Transpose {
        perm: Vec<usize>,
    },
    Unsqueeze {
        axes_attr: Option<Vec<i64>>,
    },
    Squeeze {
        axes_attr: Option<Vec<i64>>,
    },
    Gather {
        axis: i64,
    },
    GatherElements {
        axis: i64,
    },
    Expand,
    Tile,
    Range,
    ConstantOfShape {
        value: Tensor,
    },
    Cast {
        to: i64,
    },
    MatMul,
    Softmax {
        axis: i64,
    },
    ReduceMax {
        axes_attr: Option<Vec<i64>>,
        keepdims: bool,
    },
    Flatten {
        axis: i64,
    },
    TopK {
        axis: i64,
        largest: bool,
        sorted: bool,
    },
    Identity,
}

#[derive(Debug)]
struct ExecStep {
    op: ExecOp,
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
    release_after: Vec<usize>,
    #[allow(dead_code)]
    name: String,
}

pub struct CompiledGraph {
    pub metadata: HashMap<String, String>,
    num_slots: usize,
    constants: Vec<Option<Tensor>>,
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    steps: Vec<ExecStep>,
}

impl CompiledGraph {
    pub fn compile(model: OnnxModel) -> Result<Self> {
        let mut name_to_slot: HashMap<String, usize> = HashMap::new();
        let mut constants: Vec<Option<Tensor>> = Vec::new();

        let alloc_slot =
            |name: &str, map: &mut HashMap<String, usize>, consts: &mut Vec<Option<Tensor>>| {
                if let Some(&slot) = map.get(name) {
                    return slot;
                }
                let slot = consts.len();
                map.insert(name.to_string(), slot);
                consts.push(None);
                slot
            };

        for (name, tensor) in model.initializers {
            let slot = alloc_slot(&name, &mut name_to_slot, &mut constants);
            constants[slot] = Some(tensor);
        }

        let mut input_slots = Vec::with_capacity(model.inputs.len());
        for name in &model.inputs {
            input_slots.push(alloc_slot(name, &mut name_to_slot, &mut constants));
        }

        // First collect Constant nodes into constant slots and count consumers for SiLU fusion.
        let mut consumer_count: HashMap<String, usize> = HashMap::new();
        for node in &model.nodes {
            for inp in &node.inputs {
                if !inp.is_empty() {
                    *consumer_count.entry(inp.clone()).or_insert(0) += 1;
                }
            }
        }
        for out in &model.outputs {
            *consumer_count.entry(out.clone()).or_insert(0) += 1;
        }

        // Detect Sigmoid(x) -> s followed by Mul(x, s) or Mul(s, x) where s has 1 consumer.
        let mut sigmoid_producer: HashMap<String, (usize, String)> = HashMap::new();
        let mut skip_node = vec![false; model.nodes.len()];
        let mut silu_mul_input: HashMap<usize, String> = HashMap::new();

        for (idx, node) in model.nodes.iter().enumerate() {
            if node.op_type == "Sigmoid"
                && node.inputs.len() == 1
                && node.outputs.len() == 1
                && consumer_count.get(&node.outputs[0]).copied().unwrap_or(0) == 1
            {
                sigmoid_producer.insert(node.outputs[0].clone(), (idx, node.inputs[0].clone()));
            } else if node.op_type == "Mul" && node.inputs.len() == 2 {
                let a = &node.inputs[0];
                let b = &node.inputs[1];
                if let Some(&(sig_idx, ref x)) = sigmoid_producer.get(b)
                    && x == a
                {
                    skip_node[sig_idx] = true;
                    silu_mul_input.insert(idx, x.clone());
                } else if let Some(&(sig_idx, ref x)) = sigmoid_producer.get(a)
                    && x == b
                {
                    skip_node[sig_idx] = true;
                    silu_mul_input.insert(idx, x.clone());
                }
            }
        }

        let mut raw_steps: Vec<(ExecOp, Vec<Option<usize>>, Vec<Option<usize>>, String)> =
            Vec::with_capacity(model.nodes.len());

        for (idx, node) in model.nodes.iter().enumerate() {
            if skip_node[idx] {
                continue;
            }
            if node.op_type == "Constant" {
                let tensor = node
                    .attr_tensor("value")
                    .ok_or_else(|| anyhow!("Constant node '{}' missing 'value' tensor", node.name))?
                    .clone();
                if let Some(out_name) = node.outputs.first()
                    && !out_name.is_empty()
                {
                    let slot = alloc_slot(out_name, &mut name_to_slot, &mut constants);
                    constants[slot] = Some(tensor);
                }
                continue;
            }

            let (op, node_inputs): (ExecOp, Vec<String>) =
                if let Some(x_name) = silu_mul_input.get(&idx) {
                    (ExecOp::Silu, vec![x_name.clone()])
                } else {
                    (compile_op(node)?, node.inputs.clone())
                };

            let inputs = node_inputs
                .iter()
                .map(|s| {
                    if s.is_empty() {
                        None
                    } else {
                        Some(alloc_slot(s, &mut name_to_slot, &mut constants))
                    }
                })
                .collect();

            let outputs = node
                .outputs
                .iter()
                .map(|s| {
                    if s.is_empty() {
                        None
                    } else {
                        Some(alloc_slot(s, &mut name_to_slot, &mut constants))
                    }
                })
                .collect();

            raw_steps.push((op, inputs, outputs, node.name.clone()));
        }

        let mut output_slots = Vec::with_capacity(model.outputs.len());
        for name in &model.outputs {
            let slot = *name_to_slot
                .get(name)
                .ok_or_else(|| anyhow!("graph output '{name}' not produced by any node"))?;
            output_slots.push(slot);
        }

        let num_slots = constants.len();

        // Liveness analysis: find last step that reads each non-constant, non-output slot.
        let mut last_use: Vec<Option<usize>> = vec![None; num_slots];
        for (step_idx, (_, inputs, _, _)) in raw_steps.iter().enumerate() {
            for &slot_opt in inputs {
                if let Some(slot) = slot_opt {
                    last_use[slot] = Some(step_idx);
                }
            }
        }
        let mut is_keep = vec![false; num_slots];
        for (slot, c) in constants.iter().enumerate() {
            if c.is_some() {
                is_keep[slot] = true;
            }
        }
        for &slot in &output_slots {
            is_keep[slot] = true;
        }

        let mut releases_by_step: Vec<Vec<usize>> = vec![Vec::new(); raw_steps.len()];
        for (slot, last_opt) in last_use.iter().enumerate() {
            if !is_keep[slot]
                && let Some(step_idx) = last_opt
            {
                releases_by_step[*step_idx].push(slot);
            }
        }

        let steps = raw_steps
            .into_iter()
            .zip(releases_by_step)
            .map(|((op, inputs, outputs, name), release_after)| ExecStep {
                op,
                inputs,
                outputs,
                release_after,
                name,
            })
            .collect();

        Ok(Self {
            metadata: model.metadata,
            num_slots,
            constants,
            input_slots,
            output_slots,
            steps,
        })
    }

    pub fn run(&self, input: Tensor) -> Result<Tensor> {
        ensure!(
            self.input_slots.len() == 1,
            "expected 1 graph input, got {}",
            self.input_slots.len()
        );
        let mut values: Vec<Option<Tensor>> = vec![None; self.num_slots];
        values[self.input_slots[0]] = Some(input);

        for step in &self.steps {
            let get = |idx: usize| -> Result<&Tensor> {
                let slot = step
                    .inputs
                    .get(idx)
                    .and_then(|&o| o)
                    .ok_or_else(|| anyhow!("missing input {idx} for node '{}'", step.name))?;
                if let Some(c) = &self.constants[slot] {
                    return Ok(c);
                }
                values[slot]
                    .as_ref()
                    .ok_or_else(|| anyhow!("uninitialized slot {slot} for node '{}'", step.name))
            };
            let get_opt = |idx: usize| -> Option<&Tensor> {
                let slot = step.inputs.get(idx).and_then(|&o| o)?;
                self.constants[slot].as_ref().or(values[slot].as_ref())
            };

            let produced: Vec<Tensor> = match &step.op {
                ExecOp::Conv {
                    dilations,
                    group,
                    pads,
                    strides,
                } => {
                    let x = get(0)?;
                    let w = get(1)?;
                    let b = get_opt(2);
                    vec![
                        op_conv2d(x, w, b, *strides, *pads, *dilations, *group)
                            .with_context(|| format!("Conv failed at '{}'", step.name))?,
                    ]
                }
                ExecOp::Silu => {
                    let x = get(0)?.as_f32()?;
                    let mut out = vec![0.0f32; x.len()];
                    if x.len() >= 16_384 {
                        out.par_iter_mut()
                            .zip(x.par_iter())
                            .for_each(|(o, &v)| *o = v / (1.0 + (-v).exp()));
                    } else {
                        for (o, &v) in out.iter_mut().zip(x.iter()) {
                            *o = v / (1.0 + (-v).exp());
                        }
                    }
                    vec![Tensor::from_f32(get(0)?.shape.clone(), out)?]
                }
                ExecOp::Sigmoid => {
                    let x = get(0)?.as_f32()?;
                    let out: Vec<f32> = x.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    vec![Tensor::from_f32(get(0)?.shape.clone(), out)?]
                }
                ExecOp::Add => {
                    let (a, b) = (get(0)?, get(1)?);
                    if a.is_f32() && b.is_f32() {
                        vec![binary_f32(a, b, |x, y| x + y)?]
                    } else {
                        vec![binary_i64(a, b, |x, y| x + y)?]
                    }
                }
                ExecOp::Sub => {
                    let (a, b) = (get(0)?, get(1)?);
                    if a.is_f32() && b.is_f32() {
                        vec![binary_f32(a, b, |x, y| x - y)?]
                    } else {
                        vec![binary_i64(a, b, |x, y| x - y)?]
                    }
                }
                ExecOp::Mul => {
                    let (a, b) = (get(0)?, get(1)?);
                    if a.is_f32() && b.is_f32() {
                        vec![binary_f32(a, b, |x, y| x * y)?]
                    } else {
                        vec![binary_i64(a, b, |x, y| x * y)?]
                    }
                }
                ExecOp::Div => {
                    let (a, b) = (get(0)?, get(1)?);
                    if a.is_f32() && b.is_f32() {
                        vec![binary_f32(a, b, |x, y| x / y)?]
                    } else {
                        vec![binary_i64(a, b, |x, y| x / y)?]
                    }
                }
                ExecOp::Mod { fmod } => {
                    let (a, b) = (get(0)?, get(1)?);
                    if a.is_f32() && b.is_f32() {
                        let f = *fmod;
                        vec![binary_f32(a, b, move |x, y| {
                            if f {
                                x % y
                            } else {
                                ((x % y) + y) % y
                            }
                        })?]
                    } else {
                        let f = *fmod;
                        vec![binary_i64(a, b, move |x, y| {
                            if f { x % y } else { x.rem_euclid(y) }
                        })?]
                    }
                }
                ExecOp::Concat { axis } => {
                    let mut list = Vec::with_capacity(step.inputs.len());
                    for i in 0..step.inputs.len() {
                        list.push(get(i)?);
                    }
                    vec![op_concat(&list, *axis)?]
                }
                ExecOp::Split { axis, num_outputs } => {
                    let x = get(0)?;
                    let splits = get_opt(1).map(|t| t.to_i64_vec());
                    op_split(x, *axis, splits.as_deref(), *num_outputs)?
                }
                ExecOp::Slice => {
                    let x = get(0)?;
                    let starts = get(1)?.to_i64_vec();
                    let ends = get(2)?.to_i64_vec();
                    let axes = get_opt(3).map(|t| t.to_i64_vec());
                    let steps = get_opt(4).map(|t| t.to_i64_vec());
                    vec![op_slice(x, &starts, &ends, axes.as_deref(), steps.as_deref())?]
                }
                ExecOp::MaxPool {
                    kernel,
                    pads,
                    strides,
                    dilations,
                    ceil_mode,
                } => {
                    vec![op_maxpool2d(
                        get(0)?,
                        *kernel,
                        *pads,
                        *strides,
                        *dilations,
                        *ceil_mode,
                    )?]
                }
                ExecOp::ResizeNearest => {
                    let x = get(0)?;
                    let scales = get_opt(2).map(|t| t.to_f32_vec());
                    let sizes = get_opt(3).map(|t| t.to_i64_vec());
                    vec![op_resize_nearest(x, scales.as_deref(), sizes.as_deref())?]
                }
                ExecOp::Shape { start, end } => {
                    let shape = &get(0)?.shape;
                    let r = shape.len() as i64;
                    let mut s = start.unwrap_or(0);
                    let mut e = end.unwrap_or(r);
                    if s < 0 {
                        s += r;
                    }
                    if e < 0 {
                        e += r;
                    }
                    let s = s.clamp(0, r) as usize;
                    let e = e.clamp(0, r) as usize;
                    let dims: Vec<i64> = if s <= e {
                        shape[s..e].iter().map(|&d| d as i64).collect()
                    } else {
                        Vec::new()
                    };
                    vec![Tensor::from_i64(vec![dims.len()], dims)?]
                }
                ExecOp::Reshape { allowzero } => {
                    let x = get(0)?;
                    let target = get(1)?.to_i64_vec();
                    vec![op_reshape(x, &target, *allowzero)?]
                }
                ExecOp::Transpose { perm } => {
                    vec![op_transpose(get(0)?, perm)?]
                }
                ExecOp::Unsqueeze { axes_attr } => {
                    let x = get(0)?;
                    let axes = match get_opt(1) {
                        Some(t) => t.to_i64_vec(),
                        None => axes_attr
                            .clone()
                            .ok_or_else(|| anyhow!("Unsqueeze missing axes"))?,
                    };
                    vec![op_unsqueeze(x, &axes)?]
                }
                ExecOp::Squeeze { axes_attr } => {
                    let x = get(0)?;
                    let axes = get_opt(1).map(|t| t.to_i64_vec()).or_else(|| axes_attr.clone());
                    vec![op_squeeze(x, axes.as_deref())?]
                }
                ExecOp::Gather { axis } => {
                    vec![op_gather(get(0)?, get(1)?, *axis)?]
                }
                ExecOp::GatherElements { axis } => {
                    vec![op_gather_elements(get(0)?, get(1)?, *axis)?]
                }
                ExecOp::Expand => {
                    let x = get(0)?;
                    let target: Vec<usize> = get(1)?
                        .to_i64_vec()
                        .into_iter()
                        .map(|v| v as usize)
                        .collect();
                    vec![op_expand(x, &target)?]
                }
                ExecOp::Tile => {
                    let x = get(0)?;
                    let repeats: Vec<usize> = get(1)?
                        .to_i64_vec()
                        .into_iter()
                        .map(|v| v as usize)
                        .collect();
                    vec![op_tile(x, &repeats)?]
                }
                ExecOp::Range => {
                    vec![op_range(get(0)?, get(1)?, get(2)?)?]
                }
                ExecOp::ConstantOfShape { value } => {
                    let shape: Vec<usize> = get(0)?
                        .to_i64_vec()
                        .into_iter()
                        .map(|v| v as usize)
                        .collect();
                    let n = numel_of(&shape);
                    let t = match &value.data {
                        TensorData::F32(v) => Tensor::from_f32(shape, vec![v[0]; n])?,
                        TensorData::I64(v) => Tensor::from_i64(shape, vec![v[0]; n])?,
                    };
                    vec![t]
                }
                ExecOp::Cast { to } => {
                    let x = get(0)?;
                    let out = match *to {
                        1 | 11 => Tensor::from_f32(x.shape.clone(), x.to_f32_vec())?,
                        2 | 3 | 6 | 7 | 9 => Tensor::from_i64(x.shape.clone(), x.to_i64_vec())?,
                        other => bail!("unsupported Cast target dtype {other}"),
                    };
                    vec![out]
                }
                ExecOp::MatMul => {
                    vec![op_matmul(get(0)?, get(1)?)?]
                }
                ExecOp::Softmax { axis } => {
                    vec![op_softmax(get(0)?, *axis)?]
                }
                ExecOp::ReduceMax {
                    axes_attr,
                    keepdims,
                } => {
                    let x = get(0)?;
                    let axes = get_opt(1).map(|t| t.to_i64_vec()).or_else(|| axes_attr.clone());
                    vec![op_reduce_max(x, axes.as_deref(), *keepdims)?]
                }
                ExecOp::Flatten { axis } => {
                    let x = get(0)?;
                    let a = norm_axis(*axis, x.rank())?;
                    let d0: usize = x.shape[..a].iter().product();
                    let d1: usize = x.shape[a..].iter().product();
                    vec![x.with_shape(vec![d0, d1])?]
                }
                ExecOp::TopK {
                    axis,
                    largest,
                    sorted,
                } => {
                    let x = get(0)?;
                    let k = get(1)?.to_i64_vec()[0] as usize;
                    let (vals, idxs) = op_topk(x, k, *axis, *largest, *sorted)?;
                    vec![vals, idxs]
                }
                ExecOp::Identity => vec![get(0)?.clone()],
            };

            for (out_slot_opt, tensor) in step.outputs.iter().zip(produced) {
                if let Some(slot) = out_slot_opt {
                    values[*slot] = Some(tensor);
                }
            }
            for &slot in &step.release_after {
                values[slot] = None;
            }
        }

        let out_slot = self.output_slots[0];
        values[out_slot]
            .take()
            .or_else(|| self.constants[out_slot].clone())
            .ok_or_else(|| anyhow!("missing graph output tensor"))
    }
}

fn compile_op(node: &OnnxNode) -> Result<ExecOp> {
    Ok(match node.op_type.as_str() {
        "Conv" => {
            let dilations = node
                .attr_ints("dilations")
                .map(|v| [v[0] as usize, v[1] as usize])
                .unwrap_or([1, 1]);
            let group = node.attr_int("group", 1) as usize;
            let pads = node
                .attr_ints("pads")
                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
                .unwrap_or([0, 0, 0, 0]);
            let strides = node
                .attr_ints("strides")
                .map(|v| [v[0] as usize, v[1] as usize])
                .unwrap_or([1, 1]);
            ExecOp::Conv {
                dilations,
                group,
                pads,
                strides,
            }
        }
        "Sigmoid" => ExecOp::Sigmoid,
        "Add" => ExecOp::Add,
        "Sub" => ExecOp::Sub,
        "Mul" => ExecOp::Mul,
        "Div" => ExecOp::Div,
        "Mod" => ExecOp::Mod {
            fmod: node.attr_int("fmod", 0) != 0,
        },
        "Concat" => ExecOp::Concat {
            axis: node.attr_int("axis", 0),
        },
        "Split" => ExecOp::Split {
            axis: node.attr_int("axis", 0),
            num_outputs: node.outputs.len(),
        },
        "Slice" => ExecOp::Slice,
        "MaxPool" => {
            let kernel = node
                .attr_ints("kernel_shape")
                .map(|v| [v[0] as usize, v[1] as usize])
                .ok_or_else(|| anyhow!("MaxPool missing kernel_shape"))?;
            let pads = node
                .attr_ints("pads")
                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
                .unwrap_or([0, 0, 0, 0]);
            let strides = node
                .attr_ints("strides")
                .map(|v| [v[0] as usize, v[1] as usize])
                .unwrap_or([1, 1]);
            let dilations = node
                .attr_ints("dilations")
                .map(|v| [v[0] as usize, v[1] as usize])
                .unwrap_or([1, 1]);
            let ceil_mode = node.attr_int("ceil_mode", 0) != 0;
            ExecOp::MaxPool {
                kernel,
                pads,
                strides,
                dilations,
                ceil_mode,
            }
        }
        "Resize" => {
            let mode = node.attr_str("mode").unwrap_or("nearest");
            ensure!(mode == "nearest", "unsupported Resize mode '{mode}'");
            ExecOp::ResizeNearest
        }
        "Shape" => ExecOp::Shape {
            start: node.attrs.get("start").map(|_| node.attr_int("start", 0)),
            end: node.attrs.get("end").map(|_| node.attr_int("end", 0)),
        },
        "Reshape" => ExecOp::Reshape {
            allowzero: node.attr_int("allowzero", 0) != 0,
        },
        "Transpose" => {
            let perm = node
                .attr_ints("perm")
                .map(|v| v.iter().map(|&d| d as usize).collect())
                .unwrap_or_default();
            ExecOp::Transpose { perm }
        }
        "Unsqueeze" => ExecOp::Unsqueeze {
            axes_attr: node.attr_ints("axes").map(|v| v.to_vec()),
        },
        "Squeeze" => ExecOp::Squeeze {
            axes_attr: node.attr_ints("axes").map(|v| v.to_vec()),
        },
        "Gather" => ExecOp::Gather {
            axis: node.attr_int("axis", 0),
        },
        "GatherElements" => ExecOp::GatherElements {
            axis: node.attr_int("axis", 0),
        },
        "Expand" => ExecOp::Expand,
        "Tile" => ExecOp::Tile,
        "Range" => ExecOp::Range,
        "ConstantOfShape" => {
            let value = node
                .attr_tensor("value")
                .cloned()
                .unwrap_or_else(|| Tensor::scalar_f32(0.0));
            ExecOp::ConstantOfShape { value }
        }
        "Cast" => ExecOp::Cast {
            to: node.attr_int("to", 1),
        },
        "MatMul" => ExecOp::MatMul,
        "Softmax" => ExecOp::Softmax {
            axis: node.attr_int("axis", -1),
        },
        "ReduceMax" => ExecOp::ReduceMax {
            axes_attr: node.attr_ints("axes").map(|v| v.to_vec()),
            keepdims: node.attr_int("keepdims", 1) != 0,
        },
        "Flatten" => ExecOp::Flatten {
            axis: node.attr_int("axis", 1),
        },
        "TopK" => ExecOp::TopK {
            axis: node.attr_int("axis", -1),
            largest: node.attr_int("largest", 1) != 0,
            sorted: node.attr_int("sorted", 1) != 0,
        },
        "Identity" => ExecOp::Identity,
        other => bail!("unsupported ONNX operator '{other}' at node '{}'", node.name),
    })
}

fn add_bias_nchw(out: &mut [f32], bias: &[f32], n: usize, c_out: usize, spatial: usize) {
    for b in 0..n {
        let base = b * c_out * spatial;
        out[base..base + c_out * spatial]
            .par_chunks_mut(spatial)
            .enumerate()
            .for_each(|(c, slice)| {
                let bv = bias[c];
                for v in slice.iter_mut() {
                    *v += bv;
                }
            });
    }
}

fn op_conv2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    strides: [usize; 2],
    pads: [usize; 4],
    dilations: [usize; 2],
    group: usize,
) -> Result<Tensor> {
    ensure!(x.shape.len() == 4 && w.shape.len() == 4, "Conv2d expects 4D inputs");
    let (n, c_in, h_in, w_in) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (c_out, c_in_per_group, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    ensure!(
        c_in == c_in_per_group * group && c_out % group == 0,
        "invalid Conv2d group={group} for c_in={c_in}, c_out={c_out}, w={:?}",
        w.shape
    );
    let [sh, sw] = strides;
    let [pt, pl, pb, pr] = pads;
    let [dh, dw] = dilations;
    let h_out = (h_in + pt + pb - dh * (kh - 1) - 1) / sh + 1;
    let w_out = (w_in + pl + pr - dw * (kw - 1) - 1) / sw + 1;
    let spatial = h_out * w_out;

    let xd = x.as_f32()?;
    let wd = w.as_f32()?;
    let bd = match bias {
        Some(b) => Some(b.as_f32()?),
        None => None,
    };

    let mut out = vec![0.0f32; n * c_out * spatial];

    // Fast path 1: depthwise conv (group == c_in == c_out)
    if group == c_in && c_out == c_in {
        for batch in 0..n {
            let x_b = &xd[batch * c_in * h_in * w_in..];
            let o_b = &mut out[batch * c_out * spatial..(batch + 1) * c_out * spatial];
            o_b.par_chunks_mut(spatial).enumerate().for_each(|(c, oc)| {
                let xc = &x_b[c * h_in * w_in..(c + 1) * h_in * w_in];
                let wc = &wd[c * kh * kw..(c + 1) * kh * kw];
                let bv = bd.map_or(0.0, |b| b[c]);

                if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 {
                    let w0 = wc[0];
                    for (dst, &src) in oc.iter_mut().zip(xc.iter()) {
                        *dst = src * w0 + bv;
                    }
                    return;
                }

                for oh in 0..h_out {
                    let ih_base = (oh * sh) as isize - pt as isize;
                    for ow in 0..w_out {
                        let iw_base = (ow * sw) as isize - pl as isize;
                        let mut acc = bv;
                        for ky in 0..kh {
                            let ih = ih_base + (ky * dh) as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let row_off = (ih as usize) * w_in;
                            let w_row = ky * kw;
                            for kx in 0..kw {
                                let iw = iw_base + (kx * dw) as isize;
                                if iw >= 0 && iw < w_in as isize {
                                    acc += xc[row_off + iw as usize] * wc[w_row + kx];
                                }
                            }
                        }
                        oc[oh * w_out + ow] = acc;
                    }
                }
            });
        }
        return Tensor::from_f32(vec![n, c_out, h_out, w_out], out);
    }

    // Fast path 2: pointwise 1x1 conv with stride=1, pad=0, group=1
    if group == 1 && kh == 1 && kw == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && pb == 0 && pr == 0 {
        for batch in 0..n {
            let x_b = &xd[batch * c_in * spatial..(batch + 1) * c_in * spatial];
            let o_b = &mut out[batch * c_out * spatial..(batch + 1) * c_out * spatial];
            sgemm_nn(
                c_out,
                spatial,
                c_in,
                1.0,
                wd,
                c_in,
                x_b,
                spatial,
                0.0,
                o_b,
                spatial,
            );
        }
        if let Some(b) = bd {
            add_bias_nchw(&mut out, b, n, c_out, spatial);
        }
        return Tensor::from_f32(vec![n, c_out, h_out, w_out], out);
    }

    // General Conv2d: tiled im2col + SGEMM
    let c_out_g = c_out / group;
    let k_dim = c_in_per_group * kh * kw;
    // Choose a tile size over output spatial pixels so im2col stays compact in RAM/L3 (~8 MB max).
    let max_tile_elems = 2 * 1024 * 1024;
    let tile_spatial = (max_tile_elems / k_dim.max(1)).clamp(64, spatial.max(1));

    let mut col = vec![0.0f32; k_dim * tile_spatial];

    for batch in 0..n {
        for g in 0..group {
            let w_g = &wd[g * c_out_g * k_dim..(g + 1) * c_out_g * k_dim];
            let x_base = batch * c_in * h_in * w_in + g * c_in_per_group * h_in * w_in;
            let o_base = batch * c_out * spatial + g * c_out_g * spatial;

            let mut p0 = 0;
            while p0 < spatial {
                let p_len = (spatial - p0).min(tile_spatial);

                // Parallel im2col over k_dim rows (each row is one (ci, ky, kx) across p_len pixels)
                col[..k_dim * p_len]
                    .par_chunks_mut(p_len)
                    .enumerate()
                    .for_each(|(k_idx, col_row)| {
                        let ci = k_idx / (kh * kw);
                        let rem = k_idx % (kh * kw);
                        let ky = rem / kw;
                        let kx = rem % kw;
                        let x_ch = &xd[x_base + ci * h_in * w_in..x_base + (ci + 1) * h_in * w_in];
                        let ky_off = (ky * dh) as isize - pt as isize;
                        let kx_off = (kx * dw) as isize - pl as isize;
                        for local_p in 0..p_len {
                            let p = p0 + local_p;
                            let oh = p / w_out;
                            let ow = p % w_out;
                            let ih = (oh * sh) as isize + ky_off;
                            let iw = (ow * sw) as isize + kx_off;
                            col_row[local_p] = if ih >= 0
                                && ih < h_in as isize
                                && iw >= 0
                                && iw < w_in as isize
                            {
                                x_ch[ih as usize * w_in + iw as usize]
                            } else {
                                0.0
                            };
                        }
                    });

                sgemm_nn(
                    c_out_g,
                    p_len,
                    k_dim,
                    1.0,
                    w_g,
                    k_dim,
                    &col[..k_dim * p_len],
                    p_len,
                    0.0,
                    &mut out[o_base + p0..],
                    spatial,
                );
                p0 += p_len;
            }
        }
    }

    if let Some(b) = bd {
        add_bias_nchw(&mut out, b, n, c_out, spatial);
    }
    Tensor::from_f32(vec![n, c_out, h_out, w_out], out)
}

fn op_maxpool2d(
    x: &Tensor,
    kernel: [usize; 2],
    pads: [usize; 4],
    strides: [usize; 2],
    dilations: [usize; 2],
    ceil_mode: bool,
) -> Result<Tensor> {
    ensure!(x.shape.len() == 4, "MaxPool expects 4D tensor");
    let (n, c, h_in, w_in) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let [kh, kw] = kernel;
    let [pt, pl, pb, pr] = pads;
    let [sh, sw] = strides;
    let [dh, dw] = dilations;
    let h_out = if ceil_mode {
        (h_in + pt + pb - dh * (kh - 1) - 1).div_ceil(sh) + 1
    } else {
        (h_in + pt + pb - dh * (kh - 1) - 1) / sh + 1
    };
    let w_out = if ceil_mode {
        (w_in + pl + pr - dw * (kw - 1) - 1).div_ceil(sw) + 1
    } else {
        (w_in + pl + pr - dw * (kw - 1) - 1) / sw + 1
    };
    let xd = x.as_f32()?;
    let spatial = h_out * w_out;
    let mut out = vec![0.0f32; n * c * spatial];
    out.par_chunks_mut(spatial)
        .enumerate()
        .for_each(|(nc, dst)| {
            let src = &xd[nc * h_in * w_in..(nc + 1) * h_in * w_in];
            for oh in 0..h_out {
                let ih0 = (oh * sh) as isize - pt as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * sw) as isize - pl as isize;
                    let mut best = f32::NEG_INFINITY;
                    for ky in 0..kh {
                        let ih = ih0 + (ky * dh) as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let row = ih as usize * w_in;
                        for kx in 0..kw {
                            let iw = iw0 + (kx * dw) as isize;
                            if iw >= 0 && iw < w_in as isize {
                                let v = src[row + iw as usize];
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                    }
                    dst[oh * w_out + ow] = best;
                }
            }
        });
    Tensor::from_f32(vec![n, c, h_out, w_out], out)
}

fn op_resize_nearest(
    x: &Tensor,
    scales: Option<&[f32]>,
    sizes: Option<&[i64]>,
) -> Result<Tensor> {
    ensure!(x.shape.len() == 4, "Resize expects 4D NCHW tensor");
    let (n, c, h_in, w_in) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (h_out, w_out, scale_h, scale_w) = if let Some(sz) = sizes {
        let ho = sz[2] as usize;
        let wo = sz[3] as usize;
        (ho, wo, ho as f32 / h_in as f32, wo as f32 / w_in as f32)
    } else if let Some(sc) = scales {
        let ho = ((h_in as f32) * sc[2]).floor() as usize;
        let wo = ((w_in as f32) * sc[3]).floor() as usize;
        (ho, wo, sc[2], sc[3])
    } else {
        bail!("Resize requires either scales or sizes");
    };
    let xd = x.as_f32()?;
    let mut out = vec![0.0f32; n * c * h_out * w_out];
    let y_map: Vec<usize> = (0..h_out)
        .map(|oh| ((oh as f32 / scale_h).floor() as usize).min(h_in - 1))
        .collect();
    let x_map: Vec<usize> = (0..w_out)
        .map(|ow| ((ow as f32 / scale_w).floor() as usize).min(w_in - 1))
        .collect();

    out.par_chunks_mut(h_out * w_out)
        .enumerate()
        .for_each(|(nc, dst)| {
            let src = &xd[nc * h_in * w_in..(nc + 1) * h_in * w_in];
            for (oh, &ih) in y_map.iter().enumerate() {
                let srow = &src[ih * w_in..(ih + 1) * w_in];
                let drow = &mut dst[oh * w_out..(oh + 1) * w_out];
                for (ow, &iw) in x_map.iter().enumerate() {
                    drow[ow] = srow[iw];
                }
            }
        });
    Tensor::from_f32(vec![n, c, h_out, w_out], out)
}

fn op_concat(inputs: &[&Tensor], axis: i64) -> Result<Tensor> {
    ensure!(!inputs.is_empty(), "Concat requires at least one input");
    let rank = inputs[0].rank();
    let ax = norm_axis(axis, rank)?;
    let mut out_shape = inputs[0].shape.clone();
    out_shape[ax] = 0;
    for t in inputs {
        ensure!(t.rank() == rank, "Concat rank mismatch");
        for d in 0..rank {
            if d != ax {
                ensure!(t.shape[d] == out_shape[d], "Concat dim mismatch on axis {d}");
            }
        }
        out_shape[ax] += t.shape[ax];
    }
    let outer: usize = out_shape[..ax].iter().product();
    let inner: usize = out_shape[ax + 1..].iter().product();

    if inputs[0].is_f32() {
        let mut out = vec![0.0f32; numel_of(&out_shape)];
        let dst_stride = out_shape[ax] * inner;
        let mut ax_off = 0usize;
        for t in inputs {
            let src = t.as_f32()?;
            let chunk = t.shape[ax] * inner;
            for o in 0..outer {
                let s0 = o * chunk;
                let d0 = o * dst_stride + ax_off * inner;
                out[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
            }
            ax_off += t.shape[ax];
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let mut out = vec![0i64; numel_of(&out_shape)];
        let dst_stride = out_shape[ax] * inner;
        let mut ax_off = 0usize;
        for t in inputs {
            let src = t.as_i64()?;
            let chunk = t.shape[ax] * inner;
            for o in 0..outer {
                let s0 = o * chunk;
                let d0 = o * dst_stride + ax_off * inner;
                out[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
            }
            ax_off += t.shape[ax];
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_split(
    x: &Tensor,
    axis: i64,
    splits: Option<&[i64]>,
    num_outputs: usize,
) -> Result<Vec<Tensor>> {
    let ax = norm_axis(axis, x.rank())?;
    let dim = x.shape[ax];
    let sizes: Vec<usize> = match splits {
        Some(s) => s.iter().map(|&v| v as usize).collect(),
        None => {
            let base = dim.div_ceil(num_outputs);
            let mut v = Vec::with_capacity(num_outputs);
            let mut rem = dim;
            for _ in 0..num_outputs {
                let take = rem.min(base);
                v.push(take);
                rem -= take;
            }
            v
        }
    };
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let src_stride = dim * inner;

    let mut results = Vec::with_capacity(sizes.len());
    let mut ax_off = 0usize;
    for sz in sizes {
        let mut shape = x.shape.clone();
        shape[ax] = sz;
        let chunk = sz * inner;
        if x.is_f32() {
            let src = x.as_f32()?;
            let mut dst = vec![0.0f32; numel_of(&shape)];
            for o in 0..outer {
                let s0 = o * src_stride + ax_off * inner;
                let d0 = o * chunk;
                dst[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
            }
            results.push(Tensor::from_f32(shape, dst)?);
        } else {
            let src = x.as_i64()?;
            let mut dst = vec![0i64; numel_of(&shape)];
            for o in 0..outer {
                let s0 = o * src_stride + ax_off * inner;
                let d0 = o * chunk;
                dst[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
            }
            results.push(Tensor::from_i64(shape, dst)?);
        }
        ax_off += sz;
    }
    Ok(results)
}

fn op_slice(
    x: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<Tensor> {
    let rank = x.rank();
    let mut dim_starts = vec![0isize; rank];
    let mut dim_steps = vec![1isize; rank];
    let mut out_shape = x.shape.clone();

    for i in 0..starts.len() {
        let ax = match axes {
            Some(a) => norm_axis(a[i], rank)?,
            None => i,
        };
        let step = steps.map_or(1, |s| s[i]) as isize;
        ensure!(step != 0, "Slice step cannot be 0");
        let len = x.shape[ax] as i64;
        let mut st = starts[i];
        let mut en = ends[i];
        if st < 0 {
            st += len;
        }
        if en < 0 {
            en += len;
        }
        let (st, en) = if step > 0 {
            (st.clamp(0, len) as isize, en.clamp(0, len) as isize)
        } else {
            (
                st.clamp(-1, len - 1) as isize,
                en.clamp(-1, len - 1) as isize,
            )
        };
        let count = if step > 0 {
            if en > st {
                ((en - st - 1) / step + 1) as usize
            } else {
                0
            }
        } else if st > en {
            ((st - en - 1) / (-step) + 1) as usize
        } else {
            0
        };
        dim_starts[ax] = st;
        dim_steps[ax] = step;
        out_shape[ax] = count;
    }

    let in_strides = compute_strides(&x.shape);
    let out_len = numel_of(&out_shape);
    let mut coords = vec![0usize; rank];

    if x.is_f32() {
        let src = x.as_f32()?;
        let mut out = vec![0.0f32; out_len];
        for dst in out.iter_mut() {
            let mut src_idx = 0usize;
            for d in 0..rank {
                let c = (dim_starts[d] + coords[d] as isize * dim_steps[d]) as usize;
                src_idx += c * in_strides[d];
            }
            *dst = src[src_idx];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = x.as_i64()?;
        let mut out = vec![0i64; out_len];
        for dst in out.iter_mut() {
            let mut src_idx = 0usize;
            for d in 0..rank {
                let c = (dim_starts[d] + coords[d] as isize * dim_steps[d]) as usize;
                src_idx += c * in_strides[d];
            }
            *dst = src[src_idx];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_reshape(x: &Tensor, target: &[i64], allowzero: bool) -> Result<Tensor> {
    let total = x.numel();
    let mut new_shape = Vec::with_capacity(target.len());
    let mut neg_idx: Option<usize> = None;
    let mut known_prod = 1usize;

    for (i, &d) in target.iter().enumerate() {
        if d == -1 {
            ensure!(neg_idx.is_none(), "Reshape allows at most one -1 dim");
            neg_idx = Some(i);
            new_shape.push(1);
        } else if d == 0 && !allowzero {
            let copied = *x
                .shape
                .get(i)
                .ok_or_else(|| anyhow!("Reshape dim 0 at {i} exceeds input rank {}", x.rank()))?;
            new_shape.push(copied);
            known_prod *= copied;
        } else {
            ensure!(d >= 0, "invalid Reshape dim {d}");
            let u = d as usize;
            new_shape.push(u);
            known_prod *= u;
        }
    }
    if let Some(idx) = neg_idx {
        ensure!(
            known_prod > 0 && total % known_prod == 0,
            "cannot infer -1 dim in Reshape: total={total}, known_prod={known_prod}"
        );
        new_shape[idx] = total / known_prod;
    }
    x.with_shape(new_shape)
}

fn op_transpose(x: &Tensor, perm: &[usize]) -> Result<Tensor> {
    let rank = x.rank();
    let actual_perm: Vec<usize> = if perm.is_empty() {
        (0..rank).rev().collect()
    } else {
        perm.to_vec()
    };
    ensure!(actual_perm.len() == rank, "Transpose perm rank mismatch");
    let out_shape: Vec<usize> = actual_perm.iter().map(|&p| x.shape[p]).collect();
    let in_strides = compute_strides(&x.shape);
    let mapped_strides: Vec<usize> = actual_perm.iter().map(|&p| in_strides[p]).collect();
    let out_len = numel_of(&out_shape);
    let mut coords = vec![0usize; rank];

    if x.is_f32() {
        let src = x.as_f32()?;
        let mut out = vec![0.0f32; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += coords[d] * mapped_strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = x.as_i64()?;
        let mut out = vec![0i64; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += coords[d] * mapped_strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_unsqueeze(x: &Tensor, axes: &[i64]) -> Result<Tensor> {
    let out_rank = x.rank() + axes.len();
    let mut norm: Vec<usize> = axes
        .iter()
        .map(|&a| norm_axis(a, out_rank))
        .collect::<Result<_>>()?;
    norm.sort_unstable();
    let mut out_shape = Vec::with_capacity(out_rank);
    let mut in_i = 0;
    let mut ax_i = 0;
    for d in 0..out_rank {
        if ax_i < norm.len() && norm[ax_i] == d {
            out_shape.push(1);
            ax_i += 1;
        } else {
            out_shape.push(x.shape[in_i]);
            in_i += 1;
        }
    }
    x.with_shape(out_shape)
}

fn op_squeeze(x: &Tensor, axes: Option<&[i64]>) -> Result<Tensor> {
    let out_shape = match axes {
        Some(ax) => {
            let norm: Vec<usize> = ax
                .iter()
                .map(|&a| norm_axis(a, x.rank()))
                .collect::<Result<_>>()?;
            x.shape
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| if norm.contains(&i) { None } else { Some(d) })
                .collect()
        }
        None => x.shape.iter().copied().filter(|&d| d != 1).collect(),
    };
    x.with_shape(out_shape)
}

fn op_gather(data: &Tensor, indices: &Tensor, axis: i64) -> Result<Tensor> {
    let ax = norm_axis(axis, data.rank())?;
    let idx_vals = indices.to_i64_vec();
    let dim = data.shape[ax] as i64;
    let outer: usize = data.shape[..ax].iter().product();
    let inner: usize = data.shape[ax + 1..].iter().product();

    let mut out_shape = Vec::with_capacity(data.rank() - 1 + indices.rank());
    out_shape.extend_from_slice(&data.shape[..ax]);
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[ax + 1..]);

    let norm_idx: Vec<usize> = idx_vals
        .iter()
        .map(|&v| {
            let nv = if v < 0 { v + dim } else { v };
            ensure!(nv >= 0 && nv < dim, "Gather index {v} out of range 0..{dim}");
            Ok(nv as usize)
        })
        .collect::<Result<_>>()?;

    let q = norm_idx.len();
    if data.is_f32() {
        let src = data.as_f32()?;
        let mut out = vec![0.0f32; numel_of(&out_shape)];
        for o in 0..outer {
            let s_outer = o * (dim as usize) * inner;
            let d_outer = o * q * inner;
            for (j, &idx) in norm_idx.iter().enumerate() {
                let s0 = s_outer + idx * inner;
                let d0 = d_outer + j * inner;
                out[d0..d0 + inner].copy_from_slice(&src[s0..s0 + inner]);
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = data.as_i64()?;
        let mut out = vec![0i64; numel_of(&out_shape)];
        for o in 0..outer {
            let s_outer = o * (dim as usize) * inner;
            let d_outer = o * q * inner;
            for (j, &idx) in norm_idx.iter().enumerate() {
                let s0 = s_outer + idx * inner;
                let d0 = d_outer + j * inner;
                out[d0..d0 + inner].copy_from_slice(&src[s0..s0 + inner]);
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_gather_elements(data: &Tensor, indices: &Tensor, axis: i64) -> Result<Tensor> {
    let rank = data.rank();
    ensure!(indices.rank() == rank, "GatherElements rank mismatch");
    let ax = norm_axis(axis, rank)?;
    let dim = data.shape[ax] as i64;
    let in_strides = compute_strides(&data.shape);
    let idx_vals = indices.to_i64_vec();
    let out_shape = indices.shape.clone();
    let out_len = idx_vals.len();
    let mut coords = vec![0usize; rank];

    if data.is_f32() {
        let src = data.as_f32()?;
        let mut out = vec![0.0f32; out_len];
        for i in 0..out_len {
            let mut g = idx_vals[i];
            if g < 0 {
                g += dim;
            }
            ensure!(g >= 0 && g < dim, "GatherElements index {} out of range", idx_vals[i]);
            let mut src_idx = 0usize;
            for d in 0..rank {
                let c = if d == ax { g as usize } else { coords[d] };
                src_idx += c * in_strides[d];
            }
            out[i] = src[src_idx];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = data.as_i64()?;
        let mut out = vec![0i64; out_len];
        for i in 0..out_len {
            let mut g = idx_vals[i];
            if g < 0 {
                g += dim;
            }
            ensure!(g >= 0 && g < dim, "GatherElements index {} out of range", idx_vals[i]);
            let mut src_idx = 0usize;
            for d in 0..rank {
                let c = if d == ax { g as usize } else { coords[d] };
                src_idx += c * in_strides[d];
            }
            out[i] = src[src_idx];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_expand(x: &Tensor, target: &[usize]) -> Result<Tensor> {
    let out_shape = broadcast_shape(&x.shape, target)?;
    let rank = out_shape.len();
    let strides = broadcast_strides(&x.shape, rank);
    let out_len = numel_of(&out_shape);
    let mut coords = vec![0usize; rank];

    if x.is_f32() {
        let src = x.as_f32()?;
        let mut out = vec![0.0f32; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += coords[d] * strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = x.as_i64()?;
        let mut out = vec![0i64; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += coords[d] * strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_tile(x: &Tensor, repeats: &[usize]) -> Result<Tensor> {
    let rank = x.rank();
    ensure!(repeats.len() == rank, "Tile repeats length mismatch");
    let out_shape: Vec<usize> = x
        .shape
        .iter()
        .zip(repeats.iter())
        .map(|(&d, &r)| d * r)
        .collect();
    let in_strides = compute_strides(&x.shape);
    let out_len = numel_of(&out_shape);
    let mut coords = vec![0usize; rank];

    if x.is_f32() {
        let src = x.as_f32()?;
        let mut out = vec![0.0f32; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += (coords[d] % x.shape[d]) * in_strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_f32(out_shape, out)
    } else {
        let src = x.as_i64()?;
        let mut out = vec![0i64; out_len];
        for dst in out.iter_mut() {
            let mut si = 0usize;
            for d in 0..rank {
                si += (coords[d] % x.shape[d]) * in_strides[d];
            }
            *dst = src[si];
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_i64(out_shape, out)
    }
}

fn op_range(start: &Tensor, limit: &Tensor, delta: &Tensor) -> Result<Tensor> {
    if start.is_f32() {
        let s = start.as_f32()?[0];
        let l = limit.as_f32()?[0];
        let d = delta.as_f32()?[0];
        let n = (((l - s) / d).ceil() as isize).max(0) as usize;
        let out: Vec<f32> = (0..n).map(|i| s + (i as f32) * d).collect();
        Tensor::from_f32(vec![n], out)
    } else {
        let s = start.as_i64()?[0];
        let l = limit.as_i64()?[0];
        let d = delta.as_i64()?[0];
        let n = (((l - s) as f64 / d as f64).ceil() as isize).max(0) as usize;
        let out: Vec<i64> = (0..n).map(|i| s + (i as i64) * d).collect();
        Tensor::from_i64(vec![n], out)
    }
}

fn op_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ensure!(a.rank() >= 2 && b.rank() >= 2, "MatMul expects rank >= 2");
    let m = a.shape[a.rank() - 2];
    let k = a.shape[a.rank() - 1];
    let k2 = b.shape[b.rank() - 2];
    let n = b.shape[b.rank() - 1];
    ensure!(k == k2, "MatMul inner dims mismatch: {k} vs {k2}");

    let a_batch = &a.shape[..a.rank() - 2];
    let b_batch = &b.shape[..b.rank() - 2];
    let batch_shape = broadcast_shape(a_batch, b_batch)?;
    let batch_rank = batch_shape.len();
    let batch_count = numel_of(&batch_shape);

    let a_bstrides = broadcast_strides(a_batch, batch_rank);
    let b_bstrides = broadcast_strides(b_batch, batch_rank);
    let a_mat = m * k;
    let b_mat = k * n;
    let c_mat = m * n;

    let mut out_shape = batch_shape.clone();
    out_shape.push(m);
    out_shape.push(n);

    let ad = a.as_f32()?;
    let bd = b.as_f32()?;
    let mut out = vec![0.0f32; batch_count * c_mat];

    let batch_strides = compute_strides(&batch_shape);
    out.par_chunks_mut(c_mat)
        .enumerate()
        .for_each(|(bi, c_slice)| {
            let mut rem = bi;
            let mut ai = 0usize;
            let mut bi_off = 0usize;
            for d in 0..batch_rank {
                let coord = rem / batch_strides[d];
                rem %= batch_strides[d];
                ai += coord * a_bstrides[d];
                bi_off += coord * b_bstrides[d];
            }
            sgemm_nn(
                m,
                n,
                k,
                1.0,
                &ad[ai * a_mat..(ai + 1) * a_mat],
                k,
                &bd[bi_off * b_mat..(bi_off + 1) * b_mat],
                n,
                0.0,
                c_slice,
                n,
            );
        });

    Tensor::from_f32(out_shape, out)
}

fn op_softmax(x: &Tensor, axis: i64) -> Result<Tensor> {
    let ax = norm_axis(axis, x.rank())?;
    let dim = x.shape[ax];
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let src = x.as_f32()?;
    let mut out = vec![0.0f32; src.len()];

    if inner == 1 {
        out.par_chunks_mut(dim)
            .zip(src.par_chunks(dim))
            .for_each(|(dst, row)| {
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (d, &s) in dst.iter_mut().zip(row.iter()) {
                    let e = (s - max_v).exp();
                    *d = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            });
    } else {
        for o in 0..outer {
            let base = o * dim * inner;
            for i in 0..inner {
                let mut max_v = f32::NEG_INFINITY;
                for k in 0..dim {
                    let v = src[base + k * inner + i];
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum = 0.0f32;
                for k in 0..dim {
                    let e = (src[base + k * inner + i] - max_v).exp();
                    out[base + k * inner + i] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for k in 0..dim {
                    out[base + k * inner + i] *= inv;
                }
            }
        }
    }
    Tensor::from_f32(x.shape.clone(), out)
}

fn op_reduce_max(x: &Tensor, axes: Option<&[i64]>, keepdims: bool) -> Result<Tensor> {
    let rank = x.rank();
    let norm_axes: Vec<usize> = match axes {
        Some(ax) => ax
            .iter()
            .map(|&a| norm_axis(a, rank))
            .collect::<Result<_>>()?,
        None => (0..rank).collect(),
    };
    let mut out_shape = Vec::new();
    let mut kept_dims = vec![false; rank];
    for d in 0..rank {
        if norm_axes.contains(&d) {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            kept_dims[d] = true;
            out_shape.push(x.shape[d]);
        }
    }
    let out_len = numel_of(&out_shape);
    let out_strides = compute_strides(&out_shape);
    let src = x.as_f32()?;
    let mut out = vec![f32::NEG_INFINITY; out_len];

    let mut coords = vec![0usize; rank];
    for &val in src {
        let mut oi = 0usize;
        let mut od = 0usize;
        for d in 0..rank {
            if norm_axes.contains(&d) {
                if keepdims {
                    od += 1;
                }
            } else {
                oi += coords[d] * out_strides[od];
                od += 1;
            }
        }
        if val > out[oi] {
            out[oi] = val;
        }
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < x.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Tensor::from_f32(out_shape, out)
}

fn op_topk(
    x: &Tensor,
    k: usize,
    axis: i64,
    largest: bool,
    sorted: bool,
) -> Result<(Tensor, Tensor)> {
    let ax = norm_axis(axis, x.rank())?;
    let dim = x.shape[ax];
    ensure!(k <= dim, "TopK k={k} exceeds axis dim {dim}");
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out_shape = x.shape.clone();
    out_shape[ax] = k;

    let src = x.as_f32()?;
    let mut vals = vec![0.0f32; numel_of(&out_shape)];
    let mut idxs = vec![0i64; numel_of(&out_shape)];
    let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(dim);

    for o in 0..outer {
        let s_base = o * dim * inner;
        let d_base = o * k * inner;
        for i in 0..inner {
            pairs.clear();
            for j in 0..dim {
                pairs.push((src[s_base + j * inner + i], j));
            }
            let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                let ord = if largest {
                    b.0.total_cmp(&a.0)
                } else {
                    a.0.total_cmp(&b.0)
                };
                ord.then_with(|| a.1.cmp(&b.1))
            };
            if k < dim {
                pairs.select_nth_unstable_by(k - 1, cmp);
            }
            if sorted {
                pairs[..k].sort_by(cmp);
            }
            for j in 0..k {
                vals[d_base + j * inner + i] = pairs[j].0;
                idxs[d_base + j * inner + i] = pairs[j].1 as i64;
            }
        }
    }

    Ok((
        Tensor::from_f32(out_shape.clone(), vals)?,
        Tensor::from_i64(out_shape, idxs)?,
    ))
}
