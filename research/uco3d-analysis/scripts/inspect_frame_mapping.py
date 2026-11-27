
import sqlite3

db_path = r"..\data\uco3d_debug\metadata.sqlite"

conn = sqlite3.connect(db_path)
cur = conn.cursor()

sequences = [
    "20-38390-68010",
    "156-6699-92799"
]

for seq in sequences:
    print("\n" + "=" * 65)
    print("SEQUENCE:", seq)
    print("=" * 65)

    cur.execute("""
        SELECT
            frame_number,
            frame_timestamp,
            _image_path,
            _depth_path,
            _mask_path
        FROM frame_annots
        WHERE sequence_name = ?
        ORDER BY frame_number
    """, (seq,))

    rows = cur.fetchall()

    for row in rows[:5]:
        print(row)

    print("\nDernières annotations:")
    for row in rows[-3:]:
        print(row)

    print("\nTotal annotations:", len(rows))

conn.close()
