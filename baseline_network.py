"""
"  File network.py
"    - Implements the baseline DNN used for performance evaluation and traffic
"      sign recognizer in Neuro.ZERO
"    - Accepts parameters to create the baseline model with custom # of conv
"      filters
"  Author: Brady Dube
"  Course: ECE 598 - Sustainable and Dependable AI Hrdw
"""

import torch
import torch.nn as nn

# Baseline DNN for Neuro.Zero, introduced in Section 7 preamble
class BaselineNetwork(nn.Module):
	def __init__(self,
			input_dim: int = 28,
			conv_dims: list[tuple[int, int]] = [(1,2),(2,4),(4,8)],
			fc_dims: list[int] = [64, 128, 10]
			):
		super(BaselineNetwork, self).__init__()

		self.input_dim = input_dim
		self.conv_dims = conv_dims
		self.fc_dims = fc_dims
		
		# Construct the conv layers for the baseline model. This model always
		# runs during inference, regardless of step
		conv_layers = []
		for in_ch, out_ch in conv_dims:
			conv_layers.append(nn.Conv2d(kernel_size=3, in_channels=in_ch, out_channels=out_ch))
			# Footnote 1 (why did they put it there?!) notes that DNNs for
			# 	Neuro.ZERO use ReLU and maxpooling
			conv_layers.append(nn.ReLU())
			conv_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
		self.convs = nn.Sequential(*conv_layers)

		# Flatten
		self.flatten = nn.Flatten()
		
		# Construct the baseline fully connected layers
		# First, compute how wide the first FC layer needs to be
		feature_map_size = input_dim
		for dim in conv_dims:
			feature_map_size -= 2		# Loses 2 after each conv
			feature_map_size //= 2	# Loses half after each maxpool
		# Feature map size after convs
		self.feature_map_size = feature_map_size
		# Flattened size after convs
		self.flat_size = feature_map_size * feature_map_size * conv_dims[-1][1]

		# Create FC layers
		fc_layers = []
		prev_dim = self.flat_size
		for i, dim in enumerate(fc_dims):
			fc_layers.append(nn.Linear(in_features=prev_dim, out_features=dim))
			if i < (len(fc_dims) - 1):
				fc_layers.append(nn.ReLU())
			prev_dim=dim
		self.fcs = nn.Sequential(*fc_layers)
	
	def forward(self, x):
		x = self.convs(x)
		x = self.flatten(x)
		x = self.fcs(x)
		return x



		