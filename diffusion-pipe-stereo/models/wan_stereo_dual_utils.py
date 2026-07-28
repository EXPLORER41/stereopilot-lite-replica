L2R_PREFIX = 'l2r_transformer.'
R2L_PREFIX = 'r2l_transformer.'


def assign_directional_original_names(l2r_model, r2l_model):
    """Give Saver stable, non-colliding names for both Transformer copies."""
    l2r_parameters = dict(l2r_model.named_parameters())
    r2l_parameters = dict(r2l_model.named_parameters())

    if l2r_parameters.keys() != r2l_parameters.keys():
        raise RuntimeError('L2R and R2L Transformer parameter structures differ')

    for name, parameter in l2r_parameters.items():
        parameter.original_name = L2R_PREFIX + name
    for name, parameter in r2l_parameters.items():
        parameter.original_name = R2L_PREFIX + name


def shared_parameter_storage_names(l2r_model, r2l_model):
    """Return parameters that accidentally share storage across directions."""
    l2r_parameters = dict(l2r_model.named_parameters())
    r2l_parameters = dict(r2l_model.named_parameters())
    shared = []
    for name, l2r_parameter in l2r_parameters.items():
        r2l_parameter = r2l_parameters.get(name)
        if r2l_parameter is None:
            continue
        if l2r_parameter.data_ptr() == r2l_parameter.data_ptr():
            shared.append(name)
    return shared


def duplicate_parameter_original_names(*models):
    """Return Saver names that collide across one or more models."""
    seen = set()
    duplicates = []
    for model in models:
        for _, parameter in model.named_parameters():
            original_name = getattr(parameter, 'original_name', None)
            if original_name is None:
                continue
            if original_name in seen:
                duplicates.append(original_name)
            else:
                seen.add(original_name)
    return duplicates


def split_dual_state_dict(state_dict):
    """Split Saver's prefixed state dict into two official Wan-style dicts."""
    l2r_state_dict = {}
    r2l_state_dict = {}
    unexpected = []

    for name, value in state_dict.items():
        if name.startswith(L2R_PREFIX):
            l2r_state_dict[name[len(L2R_PREFIX):]] = value
        elif name.startswith(R2L_PREFIX):
            r2l_state_dict[name[len(R2L_PREFIX):]] = value
        else:
            unexpected.append(name)

    if unexpected:
        preview = ', '.join(unexpected[:5])
        raise RuntimeError(f'Unexpected unprefixed dual-backbone parameters: {preview}')
    if not l2r_state_dict or not r2l_state_dict:
        raise RuntimeError('Dual-backbone export requires both L2R and R2L parameters')
    if l2r_state_dict.keys() != r2l_state_dict.keys():
        missing_l2r = sorted(r2l_state_dict.keys() - l2r_state_dict.keys())[:5]
        missing_r2l = sorted(l2r_state_dict.keys() - r2l_state_dict.keys())[:5]
        raise RuntimeError(
            'Directional exports have different parameter structures: '
            f'missing_l2r={missing_l2r}, missing_r2l={missing_r2l}'
        )

    return l2r_state_dict, r2l_state_dict
