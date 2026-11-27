
import sqlite3
import numpy as np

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
            _viewpoint_R,
            _viewpoint_T,
            _viewpoint_focal_length,
            _viewpoint_principal_point
        FROM frame_annots
        WHERE sequence_name = ?
        ORDER BY frame_number
        LIMIT 3
    """, (seq,))

    rows = cur.fetchall()

    for frame, R_blob, T_blob, f_blob, pp_blob in rows:
        R = np.frombuffer(R_blob, dtype=np.float32).reshape(3, 3)
        T = np.frombuffer(T_blob, dtype=np.float32)
        focal = np.frombuffer(f_blob, dtype=np.float32)
        principal = np.frombuffer(pp_blob, dtype=np.float32)

        print(f"\nFRAME {frame}")
        print("Rotation R:\n", R)
        print("Translation T:", T)
        print("Focal length:", focal)
        print("Principal point:", principal)

        identity_error = np.linalg.norm(R @ R.T - np.eye(3))
        determinant = np.linalg.det(R)

        print("Rotation orthogonality error:", identity_error)
        print("Rotation determinant:", determinant)

conn.close()
