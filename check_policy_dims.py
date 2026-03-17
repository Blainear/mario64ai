import torch
ckpt = torch.load("train_dir/headless_vec_ppo/checkpoint.pt", map_location="cpu")
model = ckpt["model"]
# Get input dimension from first actor layer
first_layer = model["actor.0.weight"]
print(f"Actor input dim: {first_layer.shape[1]}")
print(f"Actor output dim (actions): {model['actor.4.weight'].shape[0]}")
