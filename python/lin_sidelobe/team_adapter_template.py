"""Template ONLY. Copy and implement based on the trained network contract.

The actual model is owned by the training teammate. Do not submit this
template as a working network. Expected two functions:
  load_cpu_model(weight_path) -> CPU model
  predict_complex(model, x: np.ndarray) -> complex 512x512 ndarray
The output must be in the input's amplitude units and axis order.
If the network predicts an SVA weight map, implement the trained
model's exact reconstruction. Do not invent a phase or normalize
the output separately.
"""
def load_cpu_model(weight_path):
    # Import exact trained network class; create with training configuration.
    # Use torch.load(weight_path, map_location="cpu", weights_only=True)
    # as appropriate, load exact state_dict with strict=True, call eval().
    raise NotImplementedError("Training architecture/configuration required.")

def predict_complex(model, x):
    # Apply exact training preprocessing, run model, invert preprocessing.
    # Return complex matrix in original scale, not just an amplitude image.
    raise NotImplementedError("Training input/output contract required.")
