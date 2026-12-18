"""Optional Neo4j graph operations and portable GraphML exports."""
from pathlib import Path
import os
import pandas as pd

RECOMMENDATIONS = {
    "BENIGN": "No attack-specific recommendation. Continue monitoring and validate unusual outliers.",
    "DDoS": "Review rate limiting, upstream filtering and service capacity controls.",
    "DoS Hulk": "Review web-service request throttling, WAF rules and saturation indicators.",
    "PortScan": "Review exposed services, segmentation and access-control logs.",
    "FTP-Patator": "Review FTP exposure, authentication policy and brute-force controls.",
    "SSH-Patator": "Review SSH exposure, key-based authentication and login throttling.",
    "Bot": "Review endpoint telemetry, outbound connections and host isolation procedures.",
    "Infiltration": "Review host integrity, downloaded files and lateral movement controls.",
}


class LocalThreatGraph:
    """NetworkX fallback with the same investigation concepts as the Neo4j path."""
    def __init__(self):
        import networkx as nx
        self.graph = nx.MultiDiGraph()

    def add_dataframe(self, frame, predictions=None, limit=5000):
        label_col = next((c for c in frame.columns if str(c).strip().lower() == "label"), None)
        pred_values = list(predictions) if predictions is not None else None
        for ordinal, (_, row) in enumerate(frame.head(limit).iterrows()):
            flow_id = f"flow_{ordinal}"
            observed = str(row[label_col]) if label_col and pd.notna(row[label_col]) else None
            predicted = str(pred_values[ordinal]) if pred_values is not None and ordinal < len(pred_values) else observed
            category = predicted or "Unknown"
            self.graph.add_node(flow_id, entity_type="NetworkFlow", observed_label=observed or "Unavailable", predicted_label=category)
            attack_id = f"attack_{category}"
            self.graph.add_node(attack_id, entity_type="AttackCategory", name=category)
            self.graph.add_edge(flow_id, attack_id, relationship="PREDICTED_AS", evidence="model_prediction" if pred_values is not None else "observed_label")
            recommendation = RECOMMENDATIONS.get(category, "Review the associated traffic evidence and validate controls for this category.")
            rec_id = f"recommendation_{category}"
            self.graph.add_node(rec_id, entity_type="SecurityRecommendation", text=recommendation)
            self.graph.add_edge(attack_id, rec_id, relationship="HAS_RECOMMENDATION", evidence="documented_guidance")
            numeric = pd.to_numeric(row, errors="coerce")
            for feature, value in numeric.dropna().nlargest(3).items():
                feature_id = f"feature_{str(feature).replace(' ', '_')}"
                self.graph.add_node(feature_id, entity_type="TrafficFeature", name=str(feature), value=float(value))
                self.graph.add_edge(flow_id, feature_id, relationship="EXHIBITS_FEATURE", evidence="record_value")
        return self

    def stats(self):
        from collections import Counter
        return {"nodes": self.graph.number_of_nodes(), "relationships": self.graph.number_of_edges(),
                "node_types": dict(Counter(data.get("entity_type", "Unknown") for _, data in self.graph.nodes(data=True)))}

    def investigate(self, flow_id, hops=3):
        if flow_id not in self.graph:
            return []
        nx = __import__("networkx")
        paths = []
        # Restrict exploration to descendants of the selected flow. This keeps
        # multi-hop investigation responsive even for thousands of records.
        reachable = list(nx.descendants(self.graph, flow_id))[:200]
        for target in reachable:
            try:
                for path in nx.all_simple_paths(self.graph, flow_id, target, cutoff=hops):
                    relationships = []
                    for left, right in zip(path, path[1:]):
                        edge_data = self.graph.get_edge_data(left, right) or {}
                        first = next(iter(edge_data.values()), {})
                        relationships.append(first.get("relationship"))
                    paths.append({"path": path, "relationships": relationships})
                    if len(paths) >= 100:
                        return paths
            except (ValueError, nx.NetworkXNoPath):
                continue
        return paths

    def query(self, attack=None):
        rows = []
        for node, data in self.graph.nodes(data=True):
            if data.get("entity_type") == "NetworkFlow":
                pred = data.get("predicted_label")
                if attack and pred != attack:
                    continue
                rows.append({"flow": node, "prediction": pred, "observed_label": data.get("observed_label"),
                             "recommendation": RECOMMENDATIONS.get(pred, "Review traffic evidence and controls.")})
        return rows


def build_local_graph(frame, predictions=None, limit=5000):
    return LocalThreatGraph().add_dataframe(frame, predictions=predictions, limit=limit)


def multi_hop_cypher(flow_id=None):
    """Parameterized Cypher for Flow -> AttackCategory -> Recommendation paths."""
    return ("MATCH p=(f:NetworkFlow)-[:PREDICTED_AS|HAS_LABEL]->(a:AttackCategory)"
            "-[:HAS_RECOMMENDATION]->(r:SecurityRecommendation) "
            "WHERE ($flow_id IS NULL OR f.id = $flow_id) RETURN p, f, a, r LIMIT 100")


def connect_from_environment():
    values = {k: os.environ.get(k) for k in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")}
    if not all(values.values()):
        return None, "Neo4j unavailable: add NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD to Colab Secrets."
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(values["NEO4J_URI"], auth=(values["NEO4J_USERNAME"], values["NEO4J_PASSWORD"]))
        driver.verify_connectivity()
        return driver, "Neo4j connection verified."
    except Exception as exc:
        return None, f"Neo4j unavailable: {type(exc).__name__}: {exc}"


def ingest_flows(driver, frame, limit=5000):
    if driver is None:
        raise RuntimeError("Graph operations require an active Neo4j connection.")
    required = ["Source IP", "Destination IP", "Label"]
    columns = {str(c).strip().lower(): c for c in frame.columns}
    def find(*names):
        return next((columns[n.lower()] for n in names if n.lower() in columns), None)
    src, dst, label = find("Source IP", "Src IP"), find("Destination IP", "Dst IP"), find("Label")
    if not all((src, dst, label)):
        raise ValueError("Graph ingestion needs Source IP, Destination IP and Label columns.")
    duration = find("Flow Duration")
    rows = []
    for _, row in frame.head(limit).iterrows():
        if pd.isna(row[src]) or pd.isna(row[dst]):
            continue
        rows.append({"src":str(row[src]), "dst":str(row[dst]), "label":str(row[label]),
                     "duration":float(row[duration]) if duration and pd.notna(row[duration]) else None})
    query = """UNWIND $rows AS r
    MERGE (s:IPAddress {address:r.src})
    MERGE (d:IPAddress {address:r.dst})
    CREATE (f:NetworkFlow {label:r.label, duration:r.duration, observedAt:datetime()})
    MERGE (s)-[:ORIGINATED]->(f)-[:TARGETS]->(d)
    WITH f, r WHERE toLower(r.label) <> 'benign'
    MERGE (a:Attack {name:r.label}) MERGE (f)-[:CLASSIFIED_AS]->(a)"""
    with driver.session() as session:
        session.run(query, rows=rows).consume()
    return len(rows)


def graph_statistics(driver):
    if driver is None:
        raise RuntimeError("Graph operations are unavailable without Neo4j credentials.")
    query = """MATCH (n) WITH labels(n)[0] AS type, count(*) AS count RETURN type, count ORDER BY type"""
    with driver.session() as session:
        return {record["type"]: record["count"] for record in session.run(query)}


def export_graphml(frame, path, limit=5000):
    import networkx as nx
    graph = nx.MultiDiGraph()
    cols = {str(c).strip().lower(): c for c in frame.columns}
    src = next((cols[n] for n in ("source ip", "src ip") if n in cols), None)
    dst = next((cols[n] for n in ("destination ip", "dst ip") if n in cols), None)
    label = cols.get("label")
    if not label:
        raise ValueError("Graph export needs a Label field.")
    for i, row in frame.head(limit).iterrows():
        category = str(row[label])
        flow = f"flow_{i}"
        graph.add_node(flow, entity_type="NetworkFlow", label=category)
        # The official machine-learning CSV archive intentionally omits endpoint
        # IP fields. Add IP nodes only when the selected CSV actually contains them.
        if src and dst and pd.notna(row[src]) and pd.notna(row[dst]):
            s, d = str(row[src]), str(row[dst])
            graph.add_node(s, entity_type="IPAddress"); graph.add_node(d, entity_type="IPAddress")
            graph.add_edge(s, flow, relationship="ORIGINATED"); graph.add_edge(flow, d, relationship="TARGETS")
        if category.strip().lower() != "benign":
            attack = f"attack_{category}"
            graph.add_node(attack, entity_type="Attack", name=category)
            graph.add_edge(flow, attack, relationship="CLASSIFIED_AS")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    return path
