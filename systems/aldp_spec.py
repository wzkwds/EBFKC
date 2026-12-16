"""Serializable RNE ALDP physics and atom order, without an OpenMM dependency."""

RNE_PHYSICAL_SYSTEM = {
    "name": "aldp_rne_ff96_obc1",
    "force_field": "AMBER ff96",
    "implicit_solvent": "OBC1 GBSA",
    "constraints": "none",
    "coordinate_unit": "nanometer",
    "nonbonded_method": "NoCutoff",
}

RNE_TOPOLOGY = {
    "num_nodes": 22,
    "dimensions": 3,
    "atom_type_labels": [0, 1, 0, 0, 1, 3, 2, 0, 1, 0, 1, 0, 0, 0, 1, 3, 2, 0, 1, 0, 0, 0],
    "bonds": [[0, 1], [1, 2], [1, 3], [1, 4], [4, 5], [4, 6], [6, 7], [6, 8],
              [8, 9], [8, 10], [8, 14], [10, 11], [10, 12], [10, 13], [14, 15],
              [14, 16], [16, 17], [16, 18], [18, 19], [18, 20], [18, 21]],
}
PHI_ATOMS = (4, 6, 8, 14)
PSI_ATOMS = (6, 8, 14, 16)


def validate_rne_physics(specification: dict) -> dict:
    """Require an explicit description of the supported unconstrained RNE target."""
    if not isinstance(specification, dict):
        raise ValueError("RNE ALDP requires physical_system metadata")
    for key, value in RNE_PHYSICAL_SYSTEM.items():
        if specification.get(key) != value:
            raise ValueError(f"RNE ALDP physical system mismatch: {key}")
    return RNE_PHYSICAL_SYSTEM.copy()
