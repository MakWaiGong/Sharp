# Task heads and loss cross-review

> **Follow-up after the initial review:** R1 (MMD numerical stability) and R3 (target-domain checks) were fixed and independently regression-tested. R2 remains an intentionally conservative anti-copy policy. Patient-level aggregation was subsequently implemented and tested, but clinical identity/provenance still require upstream verification. See [the formula audit](FORMULA_AUDIT.md) for the later evidence. The findings below preserve the initial review history and line numbers; they should not be read as the current unresolved status.

Scope: shared **task-6**, read-only review by `backbone`, 2026-12-04.
Only this review document was written. No model source, existing tests, original
input data, package environment, or download process was changed.

## Current disposition

**Normal-path contract checks passed; MMD numerical correctness needs follow-up.**
The reviewer reproduced one numerical defect with two manifestations, one
conservative anti-copy policy mismatch in the pi-branch ablation, and a missing
biological target-domain guard. All findings and reproductions were sent to
`lead` and `heads-losses`; no fix is claimed in this initial report.

The patient aggregation entrypoint was not yet available at review time, so
one-response-loss-per-patient is **not** certified end to end by this review.
The heads' scalar/endpoint-specific API and scalar response loss were tested.

References: [frozen contract](../CONTRACT.md),
[task heads](../src/bc_model/heads.py), [losses](../src/bc_model/losses.py).
Line numbers below identify the version read during the initial review and
can move after the owner applies fixes.

## Findings

### R1 — MMD distance computation is numerically unstable (reproduced)

Location: [`_kernel_mean`, losses:187–196](../src/bc_model/losses.py#L187-L196).

The kernel uses float32 `torch.cdist(...).square()` when predictions are
float32. Two independent effects were observed:

1. Finite large descriptors cause squared-distance overflow. With
   `x=[[1e20,1e20],[2e20,2e20]]` and
   `y=[[1e20,1e20],[3e20,3e20]]`, forward MMD was `0.5` but **every x gradient
   was NaN**. The existing finite-target check does not prevent this.
2. `torch.cdist`'s default matrix-multiplication path suffers subtractive
   cancellation under common coordinate offsets. At seed 611 with 32 and 37
   samples, a shared shift of 10,000 changed float32 MMD from about `0.157866`
   to `0.0800203`, while the float64 result on those same shifted input values
   remained `0.157873`. All float32 gradients were finite in this case, so
   checking only `isfinite` is insufficient.

Observed comparison:

| Common offset | float32 MMD | float64 reference on identical inputs | Absolute error |
| --- | ---: | ---: | ---: |
| 0 | 0.157865882 | 0.157865947 | 6.52e-8 |
| 100 | 0.157866001 | 0.157865932 | 6.93e-8 |
| 1,000 | 0.154098630 | 0.157866880 | 0.00376825 |
| 10,000 | 0.0800203085 | 0.157873142 | 0.07785283 |

RBF distances are translation invariant in exact arithmetic. This is a
numerical implementation issue, not biological uncertainty. Suggested owner
fix: compute distances/kernel accumulation in a sufficiently wide dtype and
avoid cancellation-prone distance evaluation, or explicitly reject unsupported
magnitudes before they enter training. Preserve gradients and masks. Verify
both finite backward at large values and translation invariance, not just a
finite forward scalar.

Minimal reproduction (executed with exit code 0, exposing NaN gradients):

```bash
cd /data/yat/BC/bc_model
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/cell2location/bin/python - <<'PY'
import torch
from bc_model.losses import _distribution_loss
torch.set_num_threads(2)
x = torch.tensor([[1e20, 1e20], [2e20, 2e20]], requires_grad=True)
y = torch.tensor([[1e20, 1e20], [3e20, 3e20]])
loss = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
loss.backward()
print(loss.item(), x.grad)

torch.manual_seed(611)
x = torch.randn(32, 3)
y = torch.randn(37, 3) + .8
for shift in (0., 100., 1000., 10000.):
    a, b = x + shift, y + shift
    mask = torch.ones_like(b, dtype=torch.bool)
    actual = _distribution_loss(a, b, mask)
    reference = _distribution_loss(a.double(), b.double(), mask)
    print(shift, actual.item(), reference.item())
PY
```

### R2 — Unused pi still suppresses composition auxiliary supervision

Location: [`_numeric_loss`, losses:125–134](../src/bc_model/losses.py#L125-L134).

With `ModelConfig(use_pi_branch=False)`, the backbone produces `h=None` and
its `z` is exactly the same whether `block.pi_prior` is supplied or removed.
Nevertheless, the loss suppresses every valid-prior row simply because a prior
is present in the block. The same target therefore has:

- unused pi present: `active_tasks=[]`, no composition auxiliary loss;
- unused pi removed: `active_tasks=['composition_base']`, nonzero loss
  (`0.0167541336` in the seeded probe).

This is conservative (it does not leak labels), but is stronger than the
contract's exclusion of **prior-fed** rows and changes supervision in the
explicit pi-branch ablation. The source comment acknowledges conservative
exclusion; `lead` must decide whether to accept/document this as a prototype
limitation or make the gate aware of actual prior usage. A flat heads-only
prediction dictionary does not independently encode whether the backbone used
pi, so any change must preserve the frozen API rather than silently inventing
another provenance convention.

### R3 — Invalid biological numeric targets are accepted as supervision

Location: [`_numeric_loss`, losses:137–139](../src/bc_model/losses.py#L137-L139).

Observed unmasked targets accepted by `compute_losses`:

- `post_composition=[-1,2,3]`, active MSE loss `3.8230431`;
- `post_density=[-1,-2,-3]`, active MSE loss `7.8163071`.

The schema checks tensor structure but does not currently enforce all target
semantics. Predictions are constrained, but that does not make such targets
valid. This is an input-domain validation gap, not a claim that real training
labels already contain these values. Suggested checks: measured composition
entries in [0,1], normalized complete composition vectors, and nonnegative
measured density/counts. Checks must occur **after masks and anti-copy gates**;
masked placeholders and partially observed composition vectors must not be
misclassified as fully observed invalid labels. Program descriptors may be
signed and must not receive an indiscriminate nonnegative restriction.

### Reproduce R2 and R3 without editing any source

```bash
cd /data/yat/BC/bc_model
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/cell2location/bin/python - <<'PY'
from dataclasses import replace
import torch
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.backbone import HierarchicalBackbone
from bc_model.heads import TaskHeads
from bc_model.losses import compute_losses
torch.set_num_threads(2)
torch.manual_seed(610)
c = ModelConfig(n_features=8, n_cell_types=3, d_model=12,
                n_regions=3, n_programs=3, use_pi_branch=False)
b = ObservationBlock(torch.randn(6, 8), torch.arange(8),
    torch.ones(8, dtype=torch.bool),
    pi_prior=torch.softmax(torch.randn(6, 3), 1),
    condition_id=0, transition_mode='drug')
m, h = HierarchicalBackbone(c).eval(), TaskHeads(c).eval()
w = dict(region_smooth=0, region_entropy=0, region_occupancy=0)
def predict(block):
    s = m(block)
    return dict(h(s['baseline'], s['conditional'], block), **s)
p = predict(b)
without = replace(b, pi_prior=None)
p_without = predict(without)
print('z delta', (p['baseline'].z-p_without['baseline'].z).abs().max().item())
y = torch.tensor([[.2, .3, .5]]).expand(6, 3)
for block, pred in ((b, p), (without, p_without)):
    result = compute_losses(pred, replace(block, targets={'composition_base': y}), w)
    print('pi present', block.pi_prior is not None, result['active_tasks'])
for name, y in (('post_composition', torch.tensor([-1., 2., 3.])),
                ('post_density', torch.tensor([-1., -2., -3.]))):
    block = replace(b, density_enabled=True, targets={name: y})
    try:
        result = compute_losses(predict(block), block, w)
        print(name, 'ACCEPTED', result['active_tasks'], result['total'].item())
    except ValueError as exc:
        print(name, 'REJECTED', str(exc))
PY
```

## Verified normal-path behavior

A 16-test in-memory standard-library `unittest` suite was executed against the
real schema, backbone, heads and loss modules. Result: **16/16 passed in
0.534 seconds, exit code 0**. No repository test file was written.

| Review check | Observed result |
| --- | --- |
| Targets absent with pi/LR evidence present | Only explicitly enabled spatial regularizers; no pseudo supervised task |
| All regularizer weights zero and no targets | Connected differentiable zero |
| Explicit false masks with malformed/NaN targets | Targets ignored, finite backward |
| Change arbitrary targets while retaining same states | Every predicted tensor unchanged |
| Unknown condition with disabled transition | All post heads and communication unavailable; scalar baseline response remains |
| Density disabled / sampled area missing | Correct `None` gates |
| Known area | `post_counts == post_density * target_area` exactly |
| pi/LR evidence on different rows | No communication prediction |
| Measured zero LR | Counts as measured evidence, unlike absent LR |
| Equal baseline and conditional states | Communication score difference exactly zero |
| Response labels per unit or non-binary | Rejected |
| Endpoint-specific baseline response | Gradient only in the selected endpoint model, no conditional response head gradient |
| Group-specific arbitrary region-label relabeling | Pair loss exactly invariant |
| Masked numeric target dimension | Prediction gradient exactly zero in that dimension |
| Identical/permuted empirical program samples | MMD zero to float64 tolerance |
| Missing distribution rows | Same MMD as dropping those rows |
| Mixed observed-dimension patterns | Matches manually calculated row-weighted subspace MMD |
| Prediction/target NaN in never-observed dimensions | Ignored with finite backward and zero missing-dimension gradient |
| 259 predicted samples and singleton target | Chunked MMD matches explicit kernel formula; finite backward |
| Unmasked nonfinite distribution target | Rejected, not silently treated as unavailable |

The suite used `torch.set_num_threads(2)`, seed 619, the specified
`cell2location` Python, `PYTHONPATH=src`, and
`PYTHONDONTWRITEBYTECODE=1`. Test names were:

```text
test_communication_requires_same_row_evidence_and_measured_zero_counts
test_density_count_gates_and_exact_area_scaling
test_endpoint_parameters_have_disjoint_support
test_equal_states_have_zero_communication_change
test_false_mask_overrides_even_malformed_target
test_missing_condition_no_post_head
test_mmd_chunks_and_singleton_match_reference
test_mmd_identical_permuted_samples_are_zero
test_mmd_mixed_subspace_reference_and_missing_gradient
test_mmd_row_mask_equals_dropping_unobserved_rows
test_no_targets_no_supervised_pseudo_labels
test_numeric_mask_has_zero_gradient_in_unmeasured_dimensions
test_region_labels_are_groupwise_permutation_invariant
test_response_is_scalar_and_binary
test_targets_do_not_change_any_head
test_unmasked_nonfinite_distribution_values_fail_loudly
```

## Mathematical and scientific limits, not hidden capabilities

- The distribution loss is a **biased empirical MMD**, with diagonal terms,
  based on the mean of three RBF kernels. Squared Euclidean distances are
  divided by the number of observed descriptor dimensions; denominator scales
  are 0.5, 2 and 8. This supports singleton empirical sets, but is not an
  unbiased sample-size correction or a clinical distribution calibration.
- Distinct observed-dimension masks produce separate marginal/subspace MMDs,
  weighted by observed row counts. Never-co-measured dimensions do not identify
  their joint distribution. Informative/nonrandom missingness is not corrected
  by this estimator. Program units/scaling must be meaningful upstream.
- Density, composition and program outputs use independent learned heads.
  Counts are algebraically consistent with density and area, but no contract
  enforces `post_composition == post_density / sum(post_density)`.
- Communication is a shared learned score difference over block-level pooled
  representations. The gate requires at least one row with both valid pi and
  LR evidence; it does not establish whole-block evidence coverage, ligand/
  receptor flux, causal signaling, or a calibrated confidence interval.
- Response heads and the loss enforce one scalar per call. They cannot, on
  their own, prevent a training loop from repeatedly calling the loss for
  multiple blocks from one patient. The patient aggregator/driver must be
  checked when available. At the initial inspection,
  `src/bc_model/model.py` did not yet exist; no end-to-end deduplication claim
  is made.
- `math-qa` independently reported that chunked region-pair supervision still
  retains O(N²) autograd storage. Its measured unique saved storage for
  N=128/256/512/1024 was 116608/462592/1842688/7355392 bytes, with finite
  backward. These measurements were supplied by that reviewer, **not rerun
  here**. Row chunking bounds a single allocation, not the whole backward
  graph. The same general distinction matters for any differentiable
  all-pairs kernel; current distribution output count is small by default.
- Passing synthetic tests establishes masks, formulas, tensor shapes, gates
  and gradient behavior only. It does not establish biological accuracy,
  therapeutic efficacy, domain transfer, or causal identifiability.
