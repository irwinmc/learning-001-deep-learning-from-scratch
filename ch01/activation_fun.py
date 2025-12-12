import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

x = torch.linspace(-5, 5, 500)
y_gelu = F.gelu(x)
y_relu = F.relu(x)
y_silu = F.silu(x)

plt.plot(x, y_gelu, label='GELU', linewidth=2)
plt.plot(x, y_relu, label='ReLU', linestyle='--')
plt.plot(x, y_silu, label='SiLU (Swish)', linestyle=':')
plt.legend()
plt.title("Activation Functions Comparison")
plt.show()
