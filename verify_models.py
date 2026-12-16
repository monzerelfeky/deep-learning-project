
import json
import torch

from predict_ensemble import ROOT, DEVICE, load_model

metadata = json.loads(
    (ROOT / "BEST_MODEL.json").read_text()
)

for member in metadata["ensemble"]["members"]:

    path = ROOT / member["checkpoint"]

    assert path.is_file(), f"Missing checkpoint: {path}"

    model = load_model(path)

    with torch.inference_mode():

        dummy = torch.zeros(
            1, 3, 384, 384,
            device=DEVICE
        )

        output = model(dummy)

    assert output.shape == (1, 200)
    assert torch.isfinite(output).all()

    print(
        member["name"],
        "PASSED",
        tuple(output.shape)
    )

    del model

print("All required models verified successfully.")
