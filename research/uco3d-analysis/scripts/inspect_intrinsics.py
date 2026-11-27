	
import sqlite3
import numpy as np

db_path = r"..\data\uco3d_debug\metadata.sqlite"

conn = sqlite3.connect(db_path)
cur = conn.cursor()

sequences = [
    ("20-38390-68010", 1920, 1080),
    ("156-6699-92799", 1080, 1920)
]

for seq, width, height in sequences:
    cur.execute("""
        SELECT
            _viewpoint_focal_length,
            _viewpoint_principal_point
        FROM frame_annots
        WHERE sequence_name = ?
        ORDER BY frame_number
        LIMIT 1
    """, (seq,))

    focal_blob, principal_blob = cur.fetchone()

    focal = np.frombuffer(focal_blob, dtype=np.float32)
    principal = np.frombuffer(principal_blob, dtype=np.float32)

    scale = min(width, height) / 2.0

    fx = focal[0] * scale
    fy = focal[1] * scale

    cx = width / 2.0 - principal[0] * scale
    cy = height / 2.0 - principal[1] * scale

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    print("\n" + "=" * 55)
    print("SEQUENCE:", seq)
    print("Image size:", width, "x", height)
    print("Camera matrix K:\n", K)
    print("fx:", fx)
    print("fy:", fy)
    print("cx:", cx)
    print("cy:", cy)

conn.close()
