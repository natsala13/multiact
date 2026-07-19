from data_loaders.humanml.scripts.motion_process import recover_from_ric

def denormalize_motion(sample, normalizer, batch_size: int, n_frames: int, data_rep: str):
    # Recover XYZ *positions* from HumanML3D vector representation
    xyz_features = 3
    
    if data_rep == 'hml_vec':
        n_joints = 22 if sample.shape[1] == 263 else 21
        # sample = data.dataset.t2m_dataset.inv_transform(sample.cpu().permute(0, 2, 3, 1)).float()
        sample = normalizer.backward(sample.permute(0, 2, 3, 1)).float()
        sample = recover_from_ric(sample, n_joints)
        sample = sample.view(-1, *sample.shape[2:]).permute(0, 2, 3, 1)  # torch.Size([1, 22, 3, 196])

    return sample, n_joints, xyz_features