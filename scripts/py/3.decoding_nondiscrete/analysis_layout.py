"""Numbered functional entry points; scientific result identities are independent."""


def _profile(base, name, families):
    return dict(base=base, families=tuple(families),
        sliding_subject=f"{base}.0.single_subject_sliding_{name}.py",
        sliding_generator=f"{base}.1.generate_jobs_sliding_{name}.py",
        sliding_group=f"{base + 1}.0.group_sliding_{name}_cluster.py",
        generalization_subject=f"{base + 2}.0.single_subject_generalization_{name}.py",
        generalization_generator=f"{base + 2}.1.generate_jobs_generalization_{name}.py",
        generalization_group=f"{base + 3}.0.group_generalization_{name}_cluster.py")


PROFILES = {
    "all": _profile(3, "all", ("standard",)),
    "session_compare": _profile(7, "session_compare", ("session_compare", "session_legacy")),
    "confidence_conditioned": _profile(11, "confidence_conditioned", ("confidence_conditioned",)),
    "confidence_distance": _profile(15, "confidence_distance", ("confidence_distance",)),
    "gateabs2": _profile(19, "gateabs2", ("gateabs2",)),
    "confidence_by_difficulty": _profile(23, "confidence_by_difficulty", ("confidence_by_difficulty",)),
}
PROFILES["confidence_conditioned"]["sliding_group"] = "12.0.group_sliding_confidence_conditioned_paired_ttest.py"

# Active cross-lock generalization excludes the historical session_legacy family.
# Preserve PROFILES' historical family declarations for old temporal helpers.
CROSS_GENERALIZATION_FAMILIES = {
    name: tuple(family for family in profile['families'] if family != 'session_legacy')
    for name, profile in PROFILES.items()
}

CROSS_LOCK = {
    "all": dict(subject="27.0.single_subject_cross_lock_generalization.py",
                generator="27.1.generate_jobs_cross_lock_generalization.py",
                group="28.0.group_cross_lock_generalization_cluster.py"),
    "session_compare": dict(subject="29.0.single_subject_cross_lock_generalization_session_compare.py",
                generator="29.1.generate_jobs_cross_lock_generalization_session_compare.py",
                group="30.0.group_cross_lock_generalization_session_compare_cluster.py"),
}

# These are Python source paths, not the historical `source` saved in result NPZs.
SOURCE_FILES = {
    "standard": PROFILES["all"]["sliding_subject"],
    "session": PROFILES["session_compare"]["sliding_subject"],
    "conditioned": PROFILES["confidence_conditioned"]["sliding_subject"],
    "distance": PROFILES["confidence_distance"]["sliding_subject"],
    "gate": PROFILES["gateabs2"]["sliding_subject"],
}
