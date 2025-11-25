from typing import Callable
from functools import partial
import torch


def create_index_table(
    source: list[str], target: list[str]
) -> tuple[list[int], list[str]]:
    """Creates list with indices to reorder joint position vector from source
    (e.g. isaac-sim) to target (e.g. tsid) based on matching the joint names.

    Args:
        source (list[str]): List of joint names
        target (list[str]): List of joint names

    Raises:
        ValueError: When the list don't have the same length
        ValueError: When reordering has failed

    Returns:
        tuple[list[int], list[str]]: Index list and reordered joint names for verification
    """
    # * To handle different length inputs, we need to filter them first
    # source_joints = set(source)
    # target_joints = set(target)
    # common_joints = source_joints.intersection(target_joints)
    # source_filtered = [joint for joint in source_joints if joint in common_joints]
    # target_filtered = [joint for joint in target_joints if joint in common_joints]
    index_mapping = []
    if len(source) != len(target):
        raise ValueError("Lists mus be of same length!")
    # get index of source in target
    for i, item in enumerate(source):
        index_mapping.append((i, target.index(item)))
    # Create index array
    index: list[int] = [None] * len(source)  # type: ignore
    for source_index, target_index in index_mapping:
        index[target_index] = source_index
    # reorder list
    reordered = [source[i] for i in index]
    # Check if indeing was correct
    for item1, item2 in zip(reordered, target):
        if item1 != item2:
            raise ValueError(f"'{item1}' is not '{item2}'")
    return index, reordered


def create_joint_reordering_fct(
    source_joint_order: list[str],
    target_joint_order: list[str],
    reordering_axis: int | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    def reorder_joints(index: list[int], joint_values: torch.Tensor) -> torch.Tensor:
        batched = len(joint_values.shape) > 1
        _index = torch.tensor(index, device=joint_values.device)
        if reordering_axis is None:
            if batched:
                return joint_values.index_select(dim=1, index=_index)
            return joint_values.index_select(dim=0, index=_index)
        return joint_values.index_select(dim=reordering_axis, index=_index)

    index, _ = create_index_table(source_joint_order, target_joint_order)
    return partial(reorder_joints, index)  # type: ignore


def create_name_reordering_fct(
    source_name_order: list[str],
    target_name_order: list[str],
) -> Callable[[list[str]], list[str]]:
    def reorder_names(index: list[int], names: list[str]) -> list[str]:
        return [names[i] for i in index]

    index, _ = create_index_table(source_name_order, target_name_order)
    return partial(reorder_names, index)  # type: ignore
