"""Audit evidence as a knowledge graph in Neo4j: control, payment, exception, evidence."""
from neo4j import GraphDatabase

CONTROL_FOR = {
    "duplicate_invoice": "AP-01 one payment per invoice",
    "just_under_approval_limit": "AP-02 limits cannot be side stepped",
    "self_approval": "AP-03 segregation of duties",
    "amount_outlier": "AP-04 unusual amounts are reviewed",
}


def connect(uri="bolt://localhost:7687", password="lab-password-local"):
    return GraphDatabase.driver(uri, auth=("neo4j", password))


def load(driver, rows, found, evidence):
    by_id = {p.pid: p for p in rows}
    links = [{"pid": pid, "vendor": by_id[pid].vendor, "control": CONTROL_FOR[reason], "reason": reason}
             for pid, reasons in found.items() for reason in reasons]
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
        session.run(
            "UNWIND $links AS l MERGE (c:Control {name: l.control}) MERGE (v:Vendor {id: l.vendor}) "
            "MERGE (p:Payment {id: l.pid}) MERGE (p)-[:PAID_TO]->(v) MERGE (p)-[:BREAKS {reason: l.reason}]->(c)",
            links=links)
        session.run(
            "UNWIND $items AS e MATCH (p:Payment {id: e.pid}) MERGE (d:Evidence {ref: e.ref}) MERGE (d)-[:SUPPORTS]->(p)",
            items=[{"pid": pid, "ref": ref} for pid, ref in evidence.items()])


def without_evidence(driver):
    """Exceptions no document supports yet, with the control each one breaks."""
    query = ("MATCH (p:Payment)-[b:BREAKS]->(c:Control) WHERE NOT (:Evidence)-[:SUPPORTS]->(p) "
             "RETURN p.id AS payment, c.name AS control ORDER BY payment, control")
    with driver.session() as session:
        return [(r["payment"], r["control"]) for r in session.run(query)]
