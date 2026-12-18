# Joint validation reporting

**RESEARCH DEVELOPMENT VALIDATION — NOT CLINICAL**

Report schema 2 names **engineering objectives**, not validated [research tasks](TASK_PROTOCOL.md). Historical row and example keys are accepted on input only. New reports use the names below; checkpoint metadata retains its original format.

`bc_model.joint_reporting` is an independent in-memory aggregation and plotting
module. It does not import a trainer, load a dataset, open hospital/test labels,
train a model, choose thresholds, or infer clinical meaning. It consumes only the
caller-supplied validation summaries and explicitly supplied validation examples.
This is a reporting interface, not evidence that training or validation was run.

## Public API

```python
from bc_model.joint_reporting import summarize_validation, write_validation_report

summary = summarize_validation(rows, source_ids=all_source_ids)
report = write_validation_report(
    new_output_directory, rows, examples=validation_examples,
    source_ids=all_source_ids,
    context={"seed": 42, "fold": "development", "trainconfig_hash": "caller-provided"},
)
```

- `summarize_validation(rows, *, source_ids=None) -> dict` is pure aggregation:
  no files, matplotlib, numpy or sklearn are required.
- `write_validation_report(output, rows, *, examples=None, source_ids=None,
  context=None) -> dict` writes an **exclusively created new directory**. Its
  parent must already exist. Existing directories, files and dangling symlinks
  are rejected; nothing is overwritten. On a filesystem/rendering failure a
  partial directory may remain: it is neither removed nor silently reused.
- `context` is a strict JSON-compatible dict or null. It is copied unchanged;
  `context_verified` is always false. Seed/fold/config-hash values are caller
  claims, not independently checked evidence. NaN and Infinity are rejected.
- `source_ids` is the complete ordered source list when supplied. Duplicate IDs
  or rows outside that list are rejected. Sources without validation rows have
  `status="unavailable"`, `reason="no validation rows"`; all-unavailable sources
  are also distinguished from evaluated sources. Without it, IDs come from rows.
- Only `split="validation"` is accepted, in both rows and examples. `train`,
  `test`, `external`, null or any other spelling is rejected. Future training
  figures need a different interface; they must not be smuggled into this one.

## Row contract

Each row must provide every field below, including nullable fields:

```text
record_id: nonempty str
source_id: nonempty str
patient_key: nonempty str | null
isolation_key: nonempty str | null
task: 'masked_reconstruction' | 'expression_moments' | 'direct_response'
endpoint: nonempty str | null
modality: nonempty str
unit: 'cell' | 'spot' | 'roi'
split: 'validation'
status: 'available' | 'unavailable'
reason: nonempty str | null
metrics: {nonempty metric_name: finite real number | null}
metric_scale: nonempty str
n_units: nonnegative int
n_features: nonnegative int
```

Direct response rows may also supply `y_true: 0 | 1 | null` and
`probability: finite number in [0,1] | null`. Booleans are not numbers in this
contract. The endpoint describes what a positive label means; `HCCresponse`
remains `HCCresponse`, never automatically renamed pCR. A null endpoint is
retained as unspecified, not given an invented clinical definition.

Only defined fields are retained in `per_record`. Additional fields are ignored
and cannot become evidence. The module does not inspect source files or verify
provenance/status claims. Each `(source_id, record_id)` must be unique. Input
objects are not mutated. Unavailable rows remain in `per_record` but their
metrics/labels/probabilities are not used as evaluation evidence. Missing or
unavailable is **never zero**. All supplied numbers are checked, including on
unavailable rows, so nonfinite values cannot reach a strict JSON report.

## Aggregation and identities

The exact comparability key is:

```text
(task, endpoint, modality, unit, metric_scale)
```

Per-source groups add `source_id`. No mean crosses a boundary in this key;
particularly there is no single overall AUROC across different endpoints.
Matching names/scale strings express a caller declaration of comparability,
not a biological equivalence check.

For each scalar metric:

1. Keep only available, non-null observations.
2. Average repeated observations for the same patient within that source and
   comparability group; multiple ROIs must not create extra patient weight.
3. Give these patient means equal weight.
4. If `patient_key` is unknown, use source-scoped `isolation_key`, or finally
   source-scoped `record_id`. These are **nonpatient groups**, not proven
   independent patients. Patient/isolation/record namespaces are distinct.

`patient_key` is the **declared global identity key** supplied by the joint data
contract (e.g. a cohort-qualified audited key), not a bare source-local number.
The reporter does not audit identities itself. Within-source aggregation uses
source plus patient key. Across at least two sources with the identical
comparability key, two summaries are emitted:

- `source_equal_macro`: equally weights each source with a defined metric. A
  patient may contribute to multiple source means. `n_source_patient_groups`
  counts such source-patient participations; `n_patients` counts distinct
  declared global patient keys among contributing sources.
- `group_equal_micro`: pools observations, averages within each declared global
  patient across sources, then weights distinct global patients equally.
  Unknown identities remain source-scoped fallback groups; they are never
  falsely merged across sources. Its `n_patients` is globally key-deduplicated.

Both expose the effective `n_sources`, `n_groups`, `n_patients`,
`n_nonpatient_groups`, `identity_basis`, `reason` and `value` for **each metric**.
Cross-source `patient_count_scope="distinct_declared_global_patient_keys"`.
`patient_independence_established` is false: keys alone are not proof of actual
identity or statistical independence. Different missingness may give different
metrics different denominators. No eligible observations yields null + reason.
Sources with validation rows but no defined metric do not contribute a zero.

### Direct response

Direct response rejects repeated `(source_id, effective patient/fallback identity, endpoint)`
response rows, even across modality/unit/scale. An unknown identity cannot prove
uniqueness; repeated isolation keys are conservatively rejected too.

Reserved metrics are always calculated from available paired label/probability
rows: `brier`, `roc_auc`, `average_precision`. Caller scalar values under those
names do not override the computed values. Other scalar metrics use the common
aggregation rule. Unpaired labels/probabilities do not contribute to response metrics.

- Brier: mean squared probability error.
- ROC-AUC: rank statistic with half credit for ties.
- Average precision: noninterpolated AP over tied-score groups.
- AUC and AP both require **both classes**, otherwise null + explicit reason.
- For cross-source micro, probabilities from the same declared global patient
  are averaged first. Contradictory true labels for that patient within a
  comparable endpoint group are rejected. Brier/AUC/AP are then recomputed on
  the deduplicated observations; per-patient AUC is not defined or averaged.
- Macro can be null when every individual source is single-class while micro
  is defined from a two-class combined population. Effective counts explain it.
- No default classification threshold, validation-tuned threshold, clinical
  claims, confidence estimates or tiny-sample clinical interpretations are made.

## Figure API and figure counts

Each reconstruction or expression example is a dict containing `source_id`, `record_id`, `task`,
`split="validation"`. It must reference an existing matching row. Unavailable
records are omitted with a reason. All geometry and numeric example values are
checked for shape and finiteness.

**Masked reconstruction** additionally supplies:

```text
pos: N x 2 numeric positions
domain: N finite numeric or string latent-domain labels
coordinate_unit: nonempty str (e.g. micrometre, pixels)
unit: cell | spot | roi, matching the referenced row
```

Produces one spatial scatter PNG. Labels mean **latent domain** only. Axes show
actual caller-provided coordinate units. No H&E overlay, cell-contact claim,
spatial reconstruction or guessed positions are produced. Missing `pos` or
`domain` means no figure plus an omission reason.

**Expression moments** additionally supplies:

```text
observed_mean: F finite feature means
predicted_mean: F finite feature means
feature_names: F nonempty strings
scale: nonempty string describing these feature means
```

Produces **one PNG with two panels**: observed-versus-predicted feature mean
scatter and observed/predicted feature-mean distribution summary. This is not
pointwise ROI registration, a spatial match, or evidence that the feature means
were calculated from paired locations. Scale appears in axes and captions.

**Direct response** defaults to rows, not examples: one probability-dot PNG per source and
endpoint using available paired labels/probabilities, with true-label groups.
Each dot is a supplied unique patient/fallback response within that source.
Endpoints are never mixed in one figure. Missing labels are not fabricated.
Response examples are ignored with an explicit explanation.

Each **source/objective has at most two figures**. Reconstruction and expression use at most two examples,
in input order; direct response uses at most two endpoint groups, in first-seen order.
Additional valid examples/endpoints are omitted with reasons, not silently
merged. A source without validation data produces no chart and remains marked
unavailable in coverage. Thus:

```text
figure_counts.total = len(figures)
figure_counts.by_task = {masked_reconstruction: count, expression_moments: count,
                         direct_response: count}
0 <= total <= 6 * number_of_sources_with_validation_rows
```

Actual counts depend on eligible examples, paired response labels and caps, **not**
merely the dataset count. Each expression image counts once, not twice. Figure omissions
are exposed in `figure_omissions`; reconstruction and expression rows without supplied examples also have
explicit omission entries.

Every caption includes **RESEARCH DEVELOPMENT VALIDATION — NOT CLINICAL**, the
actual coordinate unit/scale and limitations. Filenames use restricted ASCII
slugs plus SHA-256 prefixes, never raw source paths. Source IDs such as
`../../escape/source` cannot escape `figures/`. Source/endpoint strings remain
report labels, not paths or code.

Matplotlib uses `FigureCanvasAgg` directly, without importing pyplot or changing
the process-wide backend. Rendering runs inside `matplotlib.rc_context()` so
user rcParams are preserved. No dependency installation is performed. sklearn
is unnecessary at runtime; tied-score tests optionally compare with it when
already available. Existing numpy/matplotlib are sufficient for plots.

## Result layout and artifacts

```text
{
  schema_version: '2.0', scope: 'validation', notice,
  per_record: [normalized rows],
  source_coverage: [{source_id, status, reason, n_records, n_available_records}],
  per_source: [{source_id, task, endpoint, modality, unit, metric_scale,
                status, reason, n_records, n_available_records,
                n_groups, n_patients, n_nonpatient_groups, identity_basis,
                patient_independence_established, metrics: {name: metric}}],
  cross_source: [{task, endpoint, modality, unit, metric_scale,
                  n_sources_with_rows, metrics: {name: {
                    source_equal_macro: metric, group_equal_micro: metric}}}],
  warnings: [...]
}
```

Writing adds `context`, `context_verified`, `figures`, `figure_counts`,
`figure_omissions`, and `artifacts`, then produces:

```text
<new output>/validation.json  # complete report; allow_nan=False
<new output>/metrics.csv      # per-source and cross-source metric rows
<new output>/README.md        # methodological limits, figures and omissions
<new output>/figures/*.png    # zero or more figures
```

Null metrics appear as empty CSV cells, not zeros. Full coverage, rows and
omission reasons live in JSON; CSV is a metric projection, not a substitute for
coverage. A header-only CSV is valid for an empty report. Strict JSON is checked
before output creation for inputs/context and again when writing the report.

**Only comparable metrics may be macro-aggregated. Source differences cannot be
simply ranked.** Availability or apparent numeric performance does not establish
clinical efficacy, external validity or interchangeability of source populations.

## Synthetic test command

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/yat/BC_model/src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest \
  -q -p no:cacheprovider tests/test_joint_reporting.py
```

Tests use only synthetic arrays and temporary directories: patient equal weight,
missing/unavailable/empty data, definition boundaries, global-patient micro
deduplication, unknown identities, split rejection, finite/probability checks,
single-class response, duplicate/conflicting patient labels, rank AUC/AP ties,
path traversal, no overwrite, context strictness, figure caps and named objective PNGs.
