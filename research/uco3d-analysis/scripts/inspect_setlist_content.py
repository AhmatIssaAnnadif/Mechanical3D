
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

# 1. Nombre de séquences par subset
print("\n=== SEQUENCES PAR SUBSET ===")

cursor.execute("""
    SELECT subset, COUNT(*)
    FROM sequence_lengths
    GROUP BY subset
""")

for row in cursor.fetchall():
    print(row)

# 2. Nombre de séquences par catégorie
print("\n=== SEQUENCES PAR CATEGORIE ===")

cursor.execute("""
    SELECT category, COUNT(*)
    FROM sequence_lengths
    GROUP BY category
    ORDER BY COUNT(*) DESC
""")

for row in cursor.fetchall():
    print(row)

# 3. Catégories mécaniques intéressantes
print("\n=== CATEGORIES MECANIQUES ===")

cursor.execute("""
    SELECT sequence_name, category, super_category,
           num_frames, subset
    FROM sequence_lengths
    WHERE category IN (
        'hardware_tools',
        'tools',
        'vehicle_parts_and_miscellaneous',
        'street_building_and_construction',
        'home_maintenance_and_repair_tools'
    )
    ORDER BY category
""")

for row in cursor.fetchall():
    print(row)

# 4. Nombre total de lignes dans set_lists
print("\n=== TOTAL FRAME ENTRIES ===")

cursor.execute("SELECT COUNT(*) FROM set_lists")
print(cursor.fetchone()[0])

conn.close()
