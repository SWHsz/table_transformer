import numpy as np
from utils.dataset import (
    ISCXVPN_FlowMatrixDataset,
    load_flow_csv_as_matrix
)
import os
from config import Config
def preprocess_to_npy( out_x="./dataset/iscxvpn2016/npy/flows_X.npy", out_y="./dataset/iscxvpn2016/npy/flows_y.npy"):
    cfg_d = Config.dataset

    dataset = ISCXVPN_FlowMatrixDataset(
        root_dir=cfg_d.MATRIX_DIR,
        x=cfg_d.X,
        y=cfg_d.Y,
        z=cfg_d.Z,
        feature_cols=cfg_d.FEATURE_COLUMNS,
        app_type_by_dir=cfg_d.ISCX_VPN_APP_TYPE_BY_DIR,
        app_label_map=cfg_d.ISCX_VPN_APP_LABEL_MAP,
        cache_in_memory=False,
    )


    X = []
    Y = []

    for i, (csv_path, label) in enumerate(dataset.samples):
        mat = load_flow_csv_as_matrix(
            csv_path,
            cfg_d.X, cfg_d.Y, cfg_d.Z,
            feature_cols=cfg_d.FEATURE_COLUMNS,
        )
        T = cfg_d.X + cfg_d.Y + cfg_d.Z
        PAD_VALUE = 0.0
        if mat is None:
            print(f"Skipping {csv_path} because its length {mat.shape[0] if mat is not None else 'None'} is less than {T}")
            return None  # 直接返回 None
        elif mat.shape[0] < T:
            # padding到 T
            mat_padded = np.full((T, mat.shape[1]), PAD_VALUE, dtype=np.float32)
            mat_padded[:mat.shape[0], :] = mat
            mat = mat_padded
        X.append(mat)
        Y.append(label)

        if i % 500 == 0:
            print(f"[INFO] Processed {i}/{len(dataset.samples)}...")

    X = np.stack(X, axis=0)        # [N, T, F]
    Y = np.array(Y, dtype=np.int64)

    np.save(out_x, X)
    np.save(out_y, Y)

    print(f"[OK] Saved: {out_x}, {out_y}")


if __name__ == "__main__":
    preprocess_to_npy()
