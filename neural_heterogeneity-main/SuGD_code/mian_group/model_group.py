import os
import sys
# Ensure mian_group/ is importable
_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)
# Ensure parent SuGD_code/ is importable for layers, RecordingSequential
_parent_dir = os.path.dirname(_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

import torch.nn as nn

from layers_group import GroupHeteroRecurrentSpikingLayer
from layers import MembraneLayer
from RecordingSequential import RecordingSequential


def as_list(x):
    if type(x) is list:
        return x
    else:
        return [x]


class RSNN_GroupHetero(nn.Module):
    """RSNN where each recurrent layer divides neurons into G groups.

    Each group shares one alpha/beta pair. The group_assignment for each
    layer is determined by activation-pattern clustering after warmup.

    Usage:
        model = RSNN_GroupHetero(prms, rec=True,
                                 group_assignments=[assign_layer0, assign_layer1])
    """

    def __init__(self, prms, rec=False, group_assignments=None):
        super(RSNN_GroupHetero, self).__init__()
        nb_iunits = prms['nb_inputs']
        nb_recurrent = as_list(prms['nb_recurrent'])
        nb_ounits = prms['nb_outputs']

        if group_assignments is None:
            group_assignments = [None] * len(nb_recurrent)

        module_list = []

        module_list.append(
            GroupHeteroRecurrentSpikingLayer(
                nb_iunits, nb_recurrent[0], prms,
                group_assignment=group_assignments[0]))

        if len(nb_recurrent) > 1:
            for i in range(len(nb_recurrent) - 1):
                module_list.append(
                    GroupHeteroRecurrentSpikingLayer(
                        nb_recurrent[i], nb_recurrent[i + 1], prms,
                        group_assignment=group_assignments[i + 1]))

        module_list.append(MembraneLayer(nb_recurrent[-1], nb_ounits, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, *args):
        return self.network(args)

    @property
    def recurrent_layers(self):
        """Return all GroupHeteroRecurrentSpikingLayer instances."""
        return [m for m in self.network
                if isinstance(m, GroupHeteroRecurrentSpikingLayer)]
