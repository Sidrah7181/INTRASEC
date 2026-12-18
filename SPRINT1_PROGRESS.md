# Sprint 1 progress

## Implemented in this workspace

- Colab-first notebook with runtime detection, dependency setup, GitHub clone/access configuration, module import configuration, Drive mounting, persistent/runtime storage separation, package version display, logging, explicit training, and normal saved-model startup.
- CICIDS2017 multi-CSV upload and Drive-directory load workflows. A user-provided archive was processed into a deterministic 5% stratified compact sample across all eight files (141,538 rows, 80 columns, ~54 MB); sample metadata and usage are documented. No synthetic data is used; a separate compact dataset deliverable is available.
- Numeric feature cleaning, schema validation, row limits, reusable classifier/regressor artifacts, binary and attack-category inference, individual explanations, comparison metrics, charts, PDF report generation, optional Neo4j checks, local multi-hop graph reasoning and GraphML exports.
- Four-tab custom-styled Gradio Blocks application wired to Python backend modules.
- Explicit training-versus-startup separation. Normal startup loads saved artifacts and exposes retraining only through a confirmed administrator action.
- Binary benign/malicious model, attack-category model, schema validation, feature contribution explanations and CSV analysis exports.
- Local NetworkX threat graph with Flow to AttackCategory to SecurityRecommendation paths, TrafficFeature evidence nodes, filtering and bounded multi-hop traversal. Neo4j support remains optional.
- Requirements, `.gitignore`, setup documentation, and this progress record.

## Verification performed

- `python -m compileall -q intrasec` passed; notebook JSON and all 9 code cells parsed.
- Trained and compared ExtraTrees and RandomForest classifiers on all 141,538 sample rows (78 numeric features, 15 labels). ExtraTrees selected by macro F1: held-out accuracy 0.99661, weighted F1 0.99641, macro F1 0.79122, and macro recall 0.77220. RandomForest had slightly higher weighted F1; macro F1 was used because labels are strongly imbalanced.
- Trained and compared both Flow Duration regressors. RandomForest selected after bounding tree depth and leaf size to keep the model artifact manageable: MAE 27,331.64, RMSE 536,438.39, R² 0.99974 in dataset units. Model artifact is about 82 MiB.
- Ran classification and regression inference over the full sample; exported complete result CSVs, metrics, charts and PDF.
- Exported GraphML for 5,000 rows; exercised dashboard, training/reuse, classification inference, regression inference, report, and graph-export callbacks; constructed and launched the four-tab Gradio app locally under Gradio 6.33.1.
- Rebuilt the saved binary, attack-category and regression artifacts from the supplied compact sample. Verified normal startup readiness and inference without retraining.
- Scores use a random holdout from this sampled dataset and are not independent benchmark results; correlated flows and severe label imbalance can inflate aggregate metrics. Review per-class results before relying on the model.

## External blockers and verification limits

- The connected GitHub account had no accessible INTRASEC repository. The only accessible repository was unrelated. The user will push the delivered project manually; no GitHub writes were made.
- CIC's official download form had returned a server error during initial preparation. The user subsequently supplied the official CSV archive; all eight members were read, all ZIP CRCs passed, and 5% stratified samples were generated from every file and class. The notebook uses the compact sample by upload or Drive raw folder; downloading the full archive is not automated.
- This environment cannot execute a fresh Google Colab runtime, mount the user's Drive, access Colab Secrets, or validate the user's Neo4j instance. Those checks still require Colab and credentials. The supplied MachineLearningCSV features omit source/destination IP fields, so this sample supports flow/attack GraphML but cannot provide IPAddress nodes or Neo4j flow ingestion.
- Colab Drive mounting, Colab Secrets, and public Gradio sharing were not exercised here; local app launch succeeded. Neo4j credentials were not available. The MachineLearningCSV schema lacks endpoint IP fields, so the sample graph cannot populate IPAddress entities or Neo4j flow relationships.
- Hyperparameter comparison is represented by persisted comparison of two bounded tree candidates. A broader search can be added later if runtime budgets allow, while preserving explicit retraining and artifact versioning.

## Latest verification

- `pytest -q tests` passed with 2 tests.
- Notebook JSON and all notebook Python cells parsed successfully.
- Gradio built exactly four tabs and launched locally on port 7862.
- Saved-model traffic inference returned 1,000 preview rows and a CSV export without retraining.
- Saved-model Flow Duration inference returned 1,000 preview rows and a CSV export without retraining.
- Local NetworkX graph construction returned nodes, relationships, filtered findings and multi-hop paths.
