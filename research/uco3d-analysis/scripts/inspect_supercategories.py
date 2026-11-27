
import sqlite3
import os

db_path = os.path.join(
    os.environ["UCO3D_DATASET_ROOT"],
    "set_lists",
    "set_lists_all-categories.sqlite"
)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print("\n=== SEQUENCES PAR SUPER-CATEGORIE ===")

cursor.execute("""
    SELECT super_category, COUNT(*)
    FROM sequence_lengths
    GROUP BY super_category
    ORDER BY COUNT(*) DESC
""")

for row in cursor.fetchall():
    print(row)

print("\n=== DETAILS DES SEQUENCES ===")

cursor.execute("""
    SELECT sequence_name, category, super_category,
           num_frames, subset
    FROM sequence_lengths
    ORDER BY super_category, category
""")

for row in cursor.fetchall():
    print(row)

conn.close()
