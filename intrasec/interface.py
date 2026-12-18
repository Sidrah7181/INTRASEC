"""INTRASEC Sprint 1 investigation interface."""
from pathlib import Path
import json, logging, shutil
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt
from .config import StoragePaths
from .data import discover_csvs, load_csv_files, clean_features, validate_feature_schema
from .models import train_classifiers, train_binary_classifier, train_duration_regressors, predict, explain_prediction
from .graph import build_local_graph, export_graphml, connect_from_environment
from .reporting import create_pdf_report, export_evaluation_charts

LOG = logging.getLogger(__name__)
PATHS = StoragePaths.from_environment().ensure()
DATASET_FRAME = None
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
:root { --bg:#0B0F19; --panel:#151D2B; --card:#1C2738; --border:#2A3548; --text:#F1F5F9; --muted:#94A3B8; --red:#DC2626; }
body,.gradio-container{background:var(--bg)!important;color:var(--text)!important;font-family:Inter,sans-serif!important}.gradio-container{max-width:1600px!important}
.main-title{font-size:28px;font-weight:700}.sub-title{color:var(--muted);font-size:13px}.panel{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px}
.brand{border-bottom:1px solid var(--border);padding:8px 6px 18px;margin-bottom:12px}.brand-mark{color:var(--red);font-weight:800;letter-spacing:2px;font-size:20px}.brand-caption{font-size:11px;letter-spacing:1.4px;color:var(--muted);text-transform:uppercase}
.metric{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;min-height:78px}.metric-label{color:var(--muted);font-size:12px}.metric-value{font-size:23px;font-weight:700;margin-top:6px}.help{color:var(--muted);font-size:13px;line-height:1.5}button.primary{background:var(--red)!important;border-color:var(--red)!important}footer{display:none!important}
"""

def _metric(label, value):
    return f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>'

def _paths(root=None):
    global PATHS
    if root: PATHS = StoragePaths.from_environment(root=root).ensure()
    return PATHS

def _files(files):
    if not files: return []
    if isinstance(files,(str,Path)): files=[files]
    return [f if isinstance(f,Path) else Path(f.name if hasattr(f,"name") else f) for f in files]

def _copy_uploads(files):
    saved=[]
    for source in _files(files):
        if source.suffix.lower() != ".csv": continue
        destination=PATHS.raw/source.name
        if source.resolve()!=destination.resolve(): shutil.copy2(source,destination)
        saved.append(destination)
    return saved

def _load(files=None, limit=None):
    global DATASET_FRAME
    if not files and DATASET_FRAME is not None:
        return DATASET_FRAME.head(limit).copy() if limit else DATASET_FRAME.copy()
    paths=_copy_uploads(files) if files else discover_csvs(PATHS.raw)
    if not paths: raise FileNotFoundError(f"No CSV found. Upload a compatible flow CSV or place one in {PATHS.raw}.")
    return load_csv_files(paths,chunksize=50_000,limit_per_file=limit)

def dataset_workspace(files, root=None):
    """The single dataset entry point shared by every analytical module."""
    global DATASET_FRAME
    _paths(root)
    try:
        frame = _load(files, limit=None)
        DATASET_FRAME = frame
        stats = [["Rows", len(frame)], ["Columns", len(frame.columns)], ["Label column", "Available" if "Label" in frame else "Unavailable"], ["Storage", str(PATHS.raw)]]
        preview = frame.head(20)
        labels = frame["Label"].astype(str).value_counts().rename_axis("Label").reset_index(name="Rows") if "Label" in frame else pd.DataFrame()
        return preview, stats, labels, f"Dataset ready. Loaded once into shared application state and persisted in {PATHS.raw}. Analytical tabs will reuse this dataset."
    except Exception as exc:
        DATASET_FRAME = None
        return pd.DataFrame(), [], pd.DataFrame(), f"Dataset is not ready: {type(exc).__name__}: {exc}"

def _bundle(name):
    artifact=PATHS.models/name
    if not artifact.exists(): return None
    try:
        import joblib
        return joblib.load(artifact)
    except Exception as exc:
        LOG.warning("Unable to load %s: %s",artifact,exc); return None

def readiness(root=None):
    _paths(root)
    driver, database_status = connect_from_environment()
    if driver:
        driver.close()
    checks={"Binary classifier":(PATHS.models/"binary_classifier.joblib").exists(),"Attack-category classifier":(PATHS.models/"network_classifier.joblib").exists(),"Flow-duration regressor":(PATHS.models/"flow_duration_regressor.joblib").exists(),"Preprocessing pipelines":(PATHS.models/"network_classifier.joblib").exists(),"Feature schemas":(PATHS.models/"network_classifier.joblib").exists(),"Threat graph engine":True,"Persistent storage":PATHS.root.exists()}
    rows=[[name,"READY" if ready else "MISSING"] for name,ready in checks.items()]
    rows.append(["Neo4j database", "CONNECTED" if database_status == "Neo4j connection verified." else "OPTIONAL / UNAVAILABLE"])
    return rows,"All core saved artifacts are available." if all(checks.values()) else "Initial setup is required for missing model artifacts. Normal startup will not train models."

def overview(root=None):
    _paths(root); rows,status=readiness(); files=discover_csvs(PATHS.raw); cls=_bundle("network_classifier.joblib"); reg=_bundle("flow_duration_regressor.joblib"); metrics=[]
    if cls: metrics.append(["Attack classifier",cls.get("name","saved"),cls.get("metrics",{}).get("accuracy","—"),cls.get("metrics",{}).get("f1_macro","—")])
    if reg: metrics.append(["Flow Duration regressor",reg.get("name","saved"),reg.get("metrics",{}).get("r2","—"),reg.get("metrics",{}).get("mae","—")])
    return (_metric("CSV files available",len(files)),_metric("Model artifacts",sum(x[1]=="READY" for x in rows)),_metric("Storage","Persistent" if PATHS.root.exists() else "Missing"),_metric("Graph engine","NetworkX ready"),rows,metrics,status)

def admin_train(files,confirmation,root=None):
    _paths(root)
    if confirmation!="I confirm retraining": return "Retraining is protected. Select the confirmation phrase first.",[],[]
    try:
        frame=_load(files); X,y=clean_features(frame); binary=train_binary_classifier(X,y,PATHS.models,reuse=False); multiclass,_=train_classifiers(X,y,PATHS.models,reuse=False); regression,_=train_duration_regressors(frame,PATHS.models,reuse=False)
        metadata={"rows":len(frame),"features":list(X.columns),"labels":sorted(str(v) for v in y.unique()),"training_mode":"explicit administrator action"}
        (PATHS.models/"training_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        return f"Training completed and artifacts saved to {PATHS.models}. Normal startup will load these files.",[["Binary",binary["name"],binary["metrics"]["f1_macro"]],["Attack category",multiclass["name"],multiclass["metrics"]["f1_macro"]],["Flow Duration",regression["name"],regression["metrics"]["r2"]]],[["rows",len(frame)],["labels",y.nunique()],["numeric features",X.shape[1]]]
    except Exception as exc:
        LOG.exception("Explicit retraining failed"); return f"Training failed: {type(exc).__name__}: {exc}",[],[]

def analyze_traffic(selected_row=0):
    binary=_bundle("binary_classifier.joblib"); multiclass=_bundle("network_classifier.joblib")
    if not binary or not multiclass: return pd.DataFrame(),[],"Saved models are missing. Use explicit administrator training.",None,None
    try:
        frame=_load(None,50_000); X,observed=clean_features(frame) if "Label" in frame else (frame.apply(pd.to_numeric,errors="coerce"),None); report=validate_feature_schema(frame,multiclass["features"])
        if not report["compatible"]: return pd.DataFrame(),[],f"Incompatible CSV. Missing features: {report['missing'][:12]}",None,None
        binary_pred,binary_conf=predict(binary,X); attack_pred,attack_conf=predict(multiclass,X); result=frame.copy(); result["Observed Label"]=result["Label"] if "Label" in result else "Unavailable"; result["Binary Prediction"]=binary_pred; result["Attack Category Prediction"]=attack_pred; result["Confidence"]=attack_conf if attack_conf is not None else "Unavailable"; result["Review Priority"]=result["Binary Prediction"].map(lambda x:"Review" if str(x).upper()=="MALICIOUS" else "Routine")
        output=PATHS.results/"traffic_analysis_results.csv"; result.to_csv(output,index=False); summary=[["Total records",len(result)],["Benign",int((pd.Series(binary_pred).astype(str).str.upper()=="BENIGN").sum())],["Malicious",int((pd.Series(binary_pred).astype(str).str.upper()=="MALICIOUS").sum())],["Observed labels","Available" if observed is not None else "Unavailable"]]; explanation=explain_prediction(multiclass,X,row_index=max(0,min(int(selected_row),len(X)-1)))
        return result.head(1000),summary,f"Analysed {len(result):,} records. Predictions are model outputs and require review.",explanation,str(output)
    except Exception as exc: return pd.DataFrame(),[],f"Traffic analysis failed: {type(exc).__name__}: {exc}",None,None

def duration_analysis(selected_row=0):
    reg=_bundle("flow_duration_regressor.joblib")
    if not reg: return pd.DataFrame(),[],"Saved regressor is missing. Use explicit administrator training.",None,None
    try:
        frame=_load(None,50_000); features=frame.drop(columns=["Label","Flow Duration","Source File"],errors="ignore"); report=validate_feature_schema(frame,reg["features"],target_columns=("Label","Flow Duration"))
        if not report["compatible"]: return pd.DataFrame(),[],f"Incompatible CSV. Missing features: {report['missing'][:12]}",None,None
        predicted,_=predict(reg,features); result=frame.copy(); result["Predicted Flow Duration"]=predicted
        if "Flow Duration" in result: result["Duration Error"]=pd.to_numeric(result["Flow Duration"],errors="coerce")-result["Predicted Flow Duration"]
        output=PATHS.results/"flow_duration_analysis.csv"; result.to_csv(output,index=False); summary=[["Records",len(result)],["Units","CICIDS2017 Flow Duration units"],["Actual duration","Available" if "Flow Duration" in frame else "Unavailable"],["Saved output",str(output)]]; row=result.iloc[[max(0,min(int(selected_row),len(result)-1))]]
        return result.head(1000),summary,"Predictions estimate flow duration. Error is shown only when observed duration is present.",row.to_dict(orient="records")[0],str(output)
    except Exception as exc: return pd.DataFrame(),[],f"Flow Duration analysis failed: {type(exc).__name__}: {exc}",None,None

def graph_analysis(attack_filter=None,flow_id=None):
    try:
        frame=_load(None,5000); multiclass=_bundle("network_classifier.joblib"); preds=None
        if multiclass:
            X,_=clean_features(frame) if "Label" in frame else (frame.apply(pd.to_numeric,errors="coerce"),None)
            if validate_feature_schema(frame,multiclass["features"])["compatible"]: preds,_=predict(multiclass,X)
        local=build_local_graph(frame,predictions=preds,limit=5000); rows=local.query(attack=attack_filter or None); paths=local.investigate(flow_id or (rows[0]["flow"] if rows else "flow_0"),hops=3); graph_path=export_graphml(frame,PATHS.graphs/"investigation_graph.graphml",limit=5000)
        stats=local.stats(); return [["Nodes",stats["nodes"]],["Relationships",stats["relationships"]],["Mode","NetworkX local fallback"],["GraphML",str(graph_path)]],rows[:100],paths[:30],"The local graph uses observed labels, model predictions and documented recommendation mappings."
    except Exception as exc: return [],[],[],f"Threat graph unavailable: {type(exc).__name__}: {exc}"

def make_report():
    try:
        cls=_bundle("network_classifier.joblib"); reg=_bundle("flow_duration_regressor.joblib")
        if not cls and not reg: return None,"No saved evaluation artifacts are available."
        charts=export_evaluation_charts(cls,reg,PATHS.visualizations); path=create_pdf_report(cls,reg,PATHS.reports/"intrasec_investigation_report.pdf",{"CSV files":len(discover_csvs(PATHS.raw)),"Storage":str(PATHS.root),"Charts":len(charts)})
        return str(path),f"Report exported to {path}."
    except Exception as exc: return None,f"Report generation failed: {exc}"

def build_app():
    from packaging.version import Version
    block_args={"title":"INTRASEC | Network Threat Analysis"}
    if Version(gr.__version__).major < 6: block_args.update(css=CSS, theme=gr.themes.Base())
    with gr.Blocks(**block_args) as app:
        gr.Markdown("<div class='main-title'>INTRASEC</div><div class='sub-title'>Offline network-flow threat analysis and investigation platform</div>")
        with gr.Row():
            with gr.Column(scale=1,min_width=210,elem_classes=["panel"]):
                gr.HTML("<div class='brand'><div class='brand-mark'>INTRASEC</div><div class='brand-caption'>Network Intelligence</div></div>")
                gr.Markdown("**Investigation workflow**\n\nTraffic records → Classification → Explanation → Flow analysis → Threat intelligence → Report")
                storage=gr.Textbox(label="Persistent storage root",value=str(PATHS.root),info="Drive-backed folder in Colab"); refresh=gr.Button("Refresh readiness")
                gr.Markdown("<div class='help'>Normal startup loads saved artifacts. Training is available only through the explicit administrator action on Overview.</div>")
            with gr.Column(scale=5,min_width=650):
                with gr.Tabs():
                    with gr.Tab("Overview"):
                        gr.Markdown("## Understand the environment\nINTRASEC analyses supplied network-flow records using saved machine-learning pipelines, readable explanations and a threat-intelligence graph. It does not monitor live traffic or block connections.")
                        with gr.Row(): card_files=gr.HTML(_metric("CSV files available","—")); card_models=gr.HTML(_metric("Model artifacts","—")); card_storage=gr.HTML(_metric("Storage","—")); card_graph=gr.HTML(_metric("Graph engine","—"))
                        readiness_table=gr.Dataframe(headers=["Capability","Status"],label="System readiness",interactive=False); evaluation_table=gr.Dataframe(headers=["Model","Selected algorithm","Primary metric","Secondary metric"],label="Verified evaluation",interactive=False); overview_status=gr.Markdown()
                        with gr.Accordion("Dataset Workspace", open=True):
                            gr.Markdown("Upload or replace the shared dataset here. This is the only upload location. After validation, every analytical tab reuses the loaded data.")
                            dataset_files=gr.File(label="CICIDS2017 or compatible flow CSV",file_count="multiple",file_types=[".csv"],type="filepath"); dataset_button=gr.Button("Load dataset into shared workspace",variant="primary"); dataset_status=gr.Markdown(); dataset_preview=gr.Dataframe(label="Preview",interactive=False); dataset_stats=gr.Dataframe(headers=["Item","Value"],interactive=False); dataset_labels=gr.Dataframe(label="Label distribution",interactive=False)
                        with gr.Accordion("Administrator Panel", open=False):
                            gr.Markdown("Training is explicit and administrative. Normal startup loads existing artifacts and never retrains automatically."); admin_files=gr.File(label="Training CSV files",file_count="multiple",file_types=[".csv"],type="filepath"); confirm=gr.Dropdown(["I confirm retraining"],label="Explicit confirmation"); train_button=gr.Button("Run initial setup / retrain",variant="primary"); train_status=gr.Markdown(); train_table=gr.Dataframe(headers=["Task","Algorithm","Selection metric"],interactive=False); train_data=gr.Dataframe(headers=["Item","Value"],interactive=False)
                        report_button=gr.Button("Generate investigation report"); report_file=gr.File(); report_status=gr.Markdown()
                    with gr.Tab("Traffic Analysis"):
                        gr.Markdown("## Examine the shared dataset\n**Purpose** Identify potentially malicious records. **Input** The dataset loaded in Overview → Dataset Workspace. **Process** Validate the saved schema, apply saved preprocessing and classify. **Output** Binary status, attack category, confidence and record-level explanations."); traffic_row=gr.Number(label="Record to explain",value=0,precision=0); traffic_button=gr.Button("Analyse shared dataset with saved models",variant="primary"); traffic_status=gr.Markdown(); traffic_summary=gr.Dataframe(headers=["Finding","Value"],interactive=False); traffic_results=gr.Dataframe(label="Record-level analysis",interactive=False); traffic_explanation=gr.JSON(label="Individual prediction explanation"); traffic_download=gr.File(label="CSV export"); gr.Markdown("Observed labels remain separate from predictions. Without a Label column, results are inference only.")
                    with gr.Tab("Flow Duration Prediction"):
                        gr.Markdown("## Estimate flow behaviour\n**Purpose** Examine how long flows last. **Input** The dataset loaded in Overview → Dataset Workspace. **Process** Apply the saved regression pipeline. **Output** Predicted duration, observed duration when available, errors and exports."); duration_row=gr.Number(label="Record to inspect",value=0,precision=0); duration_button=gr.Button("Predict Flow Duration with saved model",variant="primary"); duration_status=gr.Markdown(); duration_summary=gr.Dataframe(headers=["Finding","Value"],interactive=False); duration_results=gr.Dataframe(label="Duration results",interactive=False); duration_detail=gr.JSON(label="Selected record"); duration_download=gr.File(label="CSV export"); gr.Markdown("MAE, MSE, RMSE and R² describe different aspects of regression error.")
                    with gr.Tab("Threat Intelligence Explorer"):
                        gr.Markdown("## Explore connected findings\nThe graph connects records from the shared Dataset Workspace, observed or predicted attack categories, high-valued traffic features and documented recommendations.")
                        with gr.Row(): graph_filter=gr.Textbox(label="Attack category filter",placeholder="e.g. DDoS or PortScan"); graph_flow=gr.Textbox(label="Flow identifier",placeholder="e.g. flow_0")
                        graph_button=gr.Button("Build and explore graph",variant="primary"); graph_status=gr.Markdown(); graph_stats=gr.Dataframe(headers=["Statistic","Value"],interactive=False); graph_findings=gr.Dataframe(headers=["Flow","Prediction","Observed label","Recommendation"],interactive=False); graph_paths=gr.JSON(label="Multi-hop investigation paths"); gr.Markdown("Neo4j is optional. The local NetworkX fallback remains traversable. Endpoint nodes are created only when genuine endpoint columns exist.")
        refresh.click(overview,inputs=[storage],outputs=[card_files,card_models,card_storage,card_graph,readiness_table,evaluation_table,overview_status]); dataset_button.click(dataset_workspace,inputs=[dataset_files,storage],outputs=[dataset_preview,dataset_stats,dataset_labels,dataset_status]); train_button.click(admin_train,inputs=[admin_files,confirm,storage],outputs=[train_status,train_table,train_data]); report_button.click(make_report,outputs=[report_file,report_status]); traffic_button.click(analyze_traffic,inputs=[traffic_row],outputs=[traffic_results,traffic_summary,traffic_status,traffic_explanation,traffic_download]); duration_button.click(duration_analysis,inputs=[duration_row],outputs=[duration_results,duration_summary,duration_status,duration_detail,duration_download]); graph_button.click(graph_analysis,inputs=[graph_filter,graph_flow],outputs=[graph_stats,graph_findings,graph_paths,graph_status]); app.load(overview,inputs=[storage],outputs=[card_files,card_models,card_storage,card_graph,readiness_table,evaluation_table,overview_status])
    return app

def launch_app(share=True):
    from packaging.version import Version
    args={"share":share,"show_error":True}
    if Version(gr.__version__).major >= 6: args.update(css=CSS, theme=gr.themes.Base())
    return build_app().launch(**args)
