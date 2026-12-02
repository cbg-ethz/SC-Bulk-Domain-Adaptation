# Adapted from scDEAL (https://github.com/OSU-BMBL/scDEAL, commit c0efdbca505e),
# licensed under the Apache License, Version 2.0 (see third_party/scDEAL/LICENSE).
# Modified for this benchmark: reformatted and unused code removed.
# scDEAL's model classes are partly based on PyTorch-VAE (https://github.com/AntixK/PyTorch-VAE), Copyright Anand Krishnamoorthy Subramanian 2020, Apache License 2.0 (see third_party/PyTorch-VAE/LICENSE).

import torch
from torch import nn
from torch import Tensor

# import scipy.io as sio
from copy import deepcopy


class AEBase(nn.Module):
    def __init__(self, input_dim, latent_dim=128, h_dims=[512], drop_out=0.3):

        super(AEBase, self).__init__()

        self.latent_dim = latent_dim

        modules = []
        hidden_dims = deepcopy(h_dims)

        hidden_dims.insert(0, input_dim)  

        # Build Encoder
        for i in range(1, len(hidden_dims)):
            i_dim = hidden_dims[i - 1]
            o_dim = hidden_dims[i]
            modules.append(
                nn.Sequential(
                    nn.Linear(i_dim, o_dim),
                    nn.BatchNorm1d(o_dim),
                    # nn.ReLU(),
                    nn.Dropout(drop_out),
                )
            )
            # in_channels = h_dim

        self.encoder = nn.Sequential(*modules)
        self.bottleneck = nn.Linear(hidden_dims[-1], latent_dim)

        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1])

        hidden_dims.reverse()

        for i in range(len(hidden_dims) - 2):
            modules.append(
                nn.Sequential(
                    nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                    nn.BatchNorm1d(hidden_dims[i + 1]),
                    # nn.ReLU(),
                    nn.Dropout(drop_out),
                )
            )

        self.decoder = nn.Sequential(*modules)

        self.final_layer = nn.Sequential(nn.Linear(hidden_dims[-2], hidden_dims[-1]), nn.Sigmoid())
        # self.feature_extractor =nn.Sequential(
        #     self.encoder,
        #     self.bottleneck
        # )

    def encode(self, input: Tensor):
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        """
        result = self.encoder(input)
        embedding = self.bottleneck(result)

        return embedding

    def decode(self, z: Tensor):
        """
        Maps the given latent codes
        """
        result = self.decoder_input(z)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

    def forward(self, input: Tensor, **kwargs):
        embedding = self.encode(input)
        output = self.decode(embedding)
        return output


# Model of Predictor
class Predictor(nn.Module):
    def __init__(self, input_dim, output_dim=1, h_dims=[512], drop_out=0.3):

        super(Predictor, self).__init__()

        modules = []

        hidden_dims = deepcopy(h_dims)

        hidden_dims.insert(0, input_dim)

        # Build Encoder
        for i in range(1, len(hidden_dims)):
            i_dim = hidden_dims[i - 1]
            o_dim = hidden_dims[i]

            modules.append(
                nn.Sequential(
                    nn.Linear(i_dim, o_dim),
                    nn.BatchNorm1d(o_dim),
                    nn.ReLU(),
                    nn.Dropout(drop_out),
                )
            )
            # in_channels = h_dim

        self.predictor = nn.Sequential(*modules)
        # self.output = nn.Linear(hidden_dims[-1], output_dim)

        self.output = nn.Sequential(nn.Linear(hidden_dims[-1], output_dim), nn.Sigmoid())

    def forward(self, input: Tensor, **kwargs):
        embedding = self.predictor(input)
        output = self.output(embedding)
        return output


# Model of Pretrained P
class PretrainedPredictor(AEBase):
    def __init__(
        self,
        # Params from AE model
        input_dim,
        latent_dim=128,
        h_dims=[512],
        drop_out=0.3,
        ### Parameters from predictor models
        pretrained_weights=None,
        hidden_dims_predictor=[256],
        drop_out_predictor=0.3,
        output_dim=1,
        freezed=False,
    ):

        # Construct an autoencoder model
        AEBase.__init__(self, input_dim, latent_dim, h_dims, drop_out)

        # Load pretrained weights
        if pretrained_weights is not None:
            self.load_state_dict((torch.load(pretrained_weights)))

        ## Free parameters until the bottleneck layer
        if freezed:
            bottlenect_reached = False
            for p in self.parameters():
                if bottlenect_reached and (p.shape.numel() > self.latent_dim):
                    break
                p.requires_grad = False
                print("Layer weight is freezed:", format(p.shape))
                # Stop until the bottleneck layer
                if p.shape.numel() == self.latent_dim:
                    bottlenect_reached = True
        # Only extract encoder
        del self.decoder
        del self.decoder_input
        del self.final_layer

        self.predictor = Predictor(
            input_dim=self.latent_dim,
            output_dim=output_dim,
            h_dims=hidden_dims_predictor,
            drop_out=drop_out_predictor,
        )

    def forward(self, input, **kwargs):
        embedding = self.encode(input)
        output = self.predictor(embedding)
        return output

    def predict(self, embedding, **kwargs):
        output = self.predictor(embedding)
        return output


class DaNN(nn.Module):
    def __init__(self, source_model, target_model, fix_source=False):
        super(DaNN, self).__init__()
        self.source_model = source_model
        if fix_source:
            for p in self.parameters():
                p.requires_grad = False
                print("Layer weight is freezed:", format(p.shape))
                # Stop until the bottleneck layer
        self.target_model = target_model

    def forward(self, X_source, X_target, C_target=None):

        x_src_mmd = self.source_model.encode(X_source)

        if C_target is None:
            x_tar_mmd = self.target_model.encode(X_target)
        else:
            x_tar_mmd = self.target_model.encode(X_target, C_target)

        y_src = self.source_model.predictor(x_src_mmd)
        return y_src, x_src_mmd, x_tar_mmd
