"""The duplicate and self approval tests as Snowflake SQL, run through the Snowflake connector on fakesnow (a local stand-in)."""
import fakesnow
import snowflake.connector

import detect

SQL = """
SELECT pid, 'duplicate_invoice' AS reason FROM payments
QUALIFY ROW_NUMBER() OVER (PARTITION BY vendor, invoice, amount ORDER BY pid) > 1
UNION ALL
SELECT pid, 'self_approval' FROM payments WHERE requester = approver
ORDER BY pid, reason
"""


def run(rows):
    with fakesnow.patch():
        with snowflake.connector.connect(database="audit", schema="ledger") as conn, conn.cursor() as cur:
            cur.execute("CREATE TABLE payments (pid STRING, vendor STRING, invoice STRING, amount NUMBER(12,2), requester STRING, approver STRING)")
            cur.executemany("INSERT INTO payments VALUES (%s, %s, %s, %s, %s, %s)",
                            [(p.pid, p.vendor, p.invoice, p.amount, p.requester, p.approver) for p in rows])
            return [tuple(row) for row in cur.execute(SQL).fetchall()]


if __name__ == "__main__":
    print(run(detect.population()))
