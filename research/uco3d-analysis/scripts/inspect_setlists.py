
import sqlite3
import os

dataset_root = os.environ["UCO3D_DATASET_ROOT"]
db_path = os.path.join(
    dataset_root,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
""")

tables = cursor.fetchall()

print("Tables disponibles :")
for table in tables:
    print("-", table[0])

for (table_name,) in tables:
    print(f"\n--- {table_name} ---")
    cursor.execute(f'PRAGMA table_info("{table_name}")')
    for column in cursor.fetchall():
        print(column)

conn.close()
