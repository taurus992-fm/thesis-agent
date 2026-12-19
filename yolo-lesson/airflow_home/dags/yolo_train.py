from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

ROOT = Path(__file__).resolve().parents[2]

with DAG(
    dag_id="yolo_train",
    start_date=datetime(2026, 12, 18, tzinfo=ZoneInfo("Asia/Seoul")),
    schedule="0 9 * * *",
    catchup=False,
) as dag:
    prepare = BashOperator(
        task_id="prepare",
        bash_command="python3 train_prepare.py",
        cwd=str(ROOT),
    )
    train = BashOperator(
        task_id="train",
        bash_command=(
            "set -euo pipefail\n"
            "DEVICE=$(.venv-train/bin/python -c 'import torch\n"
            "print(\"0\" if torch.cuda.is_available() else \"mps\" if torch.backends.mps.is_available() else \"cpu\")')\n"
            "echo device=$DEVICE\n"
            ".venv-train/bin/yolo detect train model=yolo11n.pt data=data/yolo/data.yaml "
            "epochs=5 imgsz=320 batch=2 workers=0 device=$DEVICE "
            "project=runs name=airflow exist_ok=True\n"
        ),
        cwd=str(ROOT),
    )
    upload = BashOperator(
        task_id="upload",
        bash_command=(
            "aws s3 cp runs/detect/runs/airflow/weights/best.pt "
            "s3://thesis-agent/models/best.pt "
            "--profile yolo-lesson --region ap-northeast-2"
        ),
        cwd=str(ROOT),
    )
    prepare >> train >> upload