"""
"  File neurozero_network.py
"    - Implements a class to create a Neuro.ZERO network, which consists
"      of a baseline network and a steppable network
"   Author: Brady Dube
"   Course: ECE 598 - Sustainable and Dependable AI Hrdw
"""
import torch
import torch.nn as nn
import copy
from baseline_network import BaselineNetwork

"""
"  Class NeuroZERONetwork:
"    - Create a wrapper around the baseline network and accelerator (steppable)
"      network that works as a regular Pytorch model
"    - Can set the number of steps after initialization, which will change
"      the number of conv filters executed on the accelerator
"""
class NeuroZERONetwork(nn.Module):
	def __init__(self,
			trained_baseline: BaselineNetwork,
			num_steps: int = 5
			):
		super(NeuroZERONetwork, self).__init__()
		
		# Copy the neurons from the trained baseline network, and freeze them
		# to prevent retraining
		self.baseline_convs = copy.deepcopy(trained_baseline.convs)
		self.flatten = nn.Flatten()
		for p in self.baseline_convs.parameters():
			p.requires_grad_(False)

		# Construct the conv layers for the accelerator. One of the sets of
		# conv layers in this list is run alongside the baseline conv layers
		self.stepped_conv_dims = self._generate_stepped_conv_dims(trained_baseline.conv_dims, num_steps)
		self.stepped_convs = nn.ModuleList([])
		for dims in self.stepped_conv_dims:
			layers = []
			for in_ch, out_ch in dims:
				layers.append(nn.Conv2d(kernel_size=3, in_channels=in_ch, out_channels=out_ch))
				layers.append(nn.ReLU())
				layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
			self.stepped_convs.append(nn.Sequential(*layers))

		# Compute what the flattened output size is for each conv step
		# Each step i+1 produces more channels than step i
		feature_map = trained_baseline.feature_map_size
		self.stepped_flat_sizes = [
			feature_map * feature_map * dims[-1][1]
			for dims in self.stepped_conv_dims
		]
		self.largest_step_flat_size = self.stepped_flat_sizes[-1]

		# Construct the first FC layer. It is sized to handle
		# the largest step, and for lower steps the remaining inputs are
		# zero padded. I believe this is what their Neuro.ZERO implementation
		# on Github did, but not 100%
		first_fc = SteppedLinear(
			baseline_flat_size=trained_baseline.flat_size,
			stepped_flat_sizes=self.stepped_flat_sizes,
			out_size=trained_baseline.fc_dims[0]
		)
		first_fc.insert_baseline_parameters(
			weight=trained_baseline.fcs[0].weight,
			bias=trained_baseline.fcs[0].bias
		)
		layers = []
		layers.append(first_fc)
		layers.append(nn.ReLU())

		# Rest of FC layers
		for l in trained_baseline.fcs[2:]:
			l_copy = copy.deepcopy(l)
			for p in l_copy.parameters():
				p.requires_grad_(False)
			layers.append(l_copy)
		self.fcs = nn.Sequential(*layers)

		# Active step, which will determine which conv layers and FC layer
		#   neurons Forward uses
		self.set_active_step(0)

	def forward(self, x):
		# Compute features from the baseline convs (in a real app, runs on
		# main MCU)
		baseline_features = self.flatten(self.baseline_convs(x))

		# Compute features from stepped convs (in a real app, runs on 
		# accelerator). Then, concatenate
		if self._active_step_idx is not None:
			stepped_features = self.flatten(self.stepped_convs[self._active_step_idx](x))
			# Concatenate both sets of features
			pad = torch.zeros(
				x.size(0),	# Batch size
				(self.largest_step_flat_size - stepped_features.shape[1]),
				device = x.device
			)
			combined_features = torch.cat([
				baseline_features, stepped_features, pad
			], dim=1)
		# If step up inference is not being run, pad the rest of the layer
		else:
			pad = torch.zeros(
        		x.size(0),
        		self.largest_step_flat_size,
        		device=x.device
   			)
			combined_features = torch.cat([baseline_features, pad], dim=1)
		return self.fcs(combined_features)
	
	# Set the active step. This will:
	#   1) Change which conv layers are run
	#   2) Change which weights are frozen in the first FC layer
	def set_active_step(self, step: int):
		if step == 0:
			self._active_step_idx = None
		else:
			self._active_step_idx = step-1
		self.fcs[0].set_active_step(step)

	# Helper function to generate the conv dims for each step
	# Returns a list containing num_steps lists of the conv dims
	# Example: [(1,2),(2,4),(4,8)] with num_steps = 3 will return:
	#   [(1,2),(2,4),(4,8)]			(Step 1)
	#   [(1,4),(4,8),(8,16)]		(Step 2)
	#   [(1,8),(8,16),(16,32)]		(Step 3)
	def _generate_stepped_conv_dims(
			self,
			baseline_conv_dims: list[tuple[int, int]],
			num_steps: int
			):
		stepped_conv_dims = []
		for i in range(num_steps):
			step = [(a*(2**i), b*(2**i)) for a, b in baseline_conv_dims]
			step[0] = (baseline_conv_dims[0][0], step[0][1])
			stepped_conv_dims.append(step)
		return stepped_conv_dims


"""
"  Class SteppedLinear:
"    - Since the output of the conv layers running on the accelerator must   
"      feed to the same FC layers running on the main MCU, the first linear 
"      layer has to be wider.
"    - In addition, Neuro.ZERO requires that the neurons from the baseline
"      network (which run on the main MCU) remain frozen while training the ones
"      from the stepped network (which run on the accelerator).
"    - This class is a custom linear layer with these modifications.
"    - Phew.
"""
class SteppedLinear(nn.Module):
	def __init__(self,
			baseline_flat_size: int,
			stepped_flat_sizes: list[int],
			out_size: int
			):
		super().__init__()

		# Create vars for baseline neurons
		self.register_buffer('baseline_weight', torch.zeros(out_size, 
			baseline_flat_size))
		self.register_buffer(('baseline_bias'), torch.zeros(out_size))

		# Create a weight matrix for each step, so that each is modified
		# independently during backprop
		self.largest_stepped_flat_size = max(stepped_flat_sizes)
		self.stepped_weights = nn.ParameterList([
			nn.Parameter(torch.empty(out_size, flat_size)) 
			for flat_size in stepped_flat_sizes
		])
		for w in self.stepped_weights:
			nn.init.zeros_(w)

		# Keep track of the active step (as an index in the array)
		self._active_step_idx = None

	def insert_baseline_parameters(self, weight, bias):
		# Self explanatory
		with torch.no_grad():
			self.baseline_weight.copy_(weight)
			self.baseline_bias.copy_(bias)

	# Function to only enable grad for steps that are active
	def set_active_step(self, step: int):
		if step == 0:
			self._active_step_idx = None
		else:
			self._active_step_idx = step-1
		for i, w in enumerate(self.stepped_weights):
			w.requires_grad_(i == self._active_step_idx)
	
	def forward(self, x):
		# Add padding: different amount for each step
		if self._active_step_idx is not None:
			w = self.stepped_weights[self._active_step_idx]
			pad_size = self.largest_stepped_flat_size - w.shape[1]
			w_padded = nn.functional.pad(w, (0, pad_size))
		# Otherwise (step up inference is not being run)
		else:
			w_padded = torch.zeros(
				self.baseline_weight.shape[0],
				self.largest_stepped_flat_size,
				device=x.device
			)

		# Input should be baseline input concatenated with stepped input
		W = torch.cat([self.baseline_weight, w_padded], dim=1)
		return nn.functional.linear(x, W, self.baseline_bias)

	# Print the in and out sizes for debugging purposes
	def __repr__(self):
		sizes = ', '.join(str(w.shape[1]) for w in self.stepped_weights)
		return (f"SteppedLinear(in_features={self.baseline_weight.shape[1]}"
			f"+[{sizes}](active={self._active_step_idx}), "
			f"out_features={self.baseline_weight.shape[0]})"
		)


if __name__ == "__main__":
	x = NeuroZERONetwork(BaselineNetwork())
	print("Test Neuro.ZERO Network Structure\n" + ("-"*40))
	print("Baseline convolutional layers:")
	print(x.baseline_convs)
	print("\nStepped convolutional layers:")
	print(x.stepped_convs)
	print("\nFully connected layers:")
	print(x.fcs)