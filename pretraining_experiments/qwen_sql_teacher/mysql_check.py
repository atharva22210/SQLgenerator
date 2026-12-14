"""Bounded real-MySQL integration check without binding/building a GPU function."""
import json
import modal
from .launch import mysql_image

app = modal.App('sqlgen-qwen-mysql-checks')


@app.function(image=mysql_image,cpu=2,memory=4096,timeout=600,retries=0,scaledown_window=2)
def check():
    """Exercise the same executor used by the production filtering stage."""
    from .execution import integration_check
    return integration_check()


@app.local_entrypoint()
def main():
    print(json.dumps(check.remote(),indent=2))
