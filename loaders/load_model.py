"""
Check peptide embeddings against spectra
- How many peptides are unique.
- How spread out each space's variance is.
- Paired CKA
- Mutual k-NN
- Best FOSCTTM achievable with all pairs
- How well length, charge can be predicted from each space
"""
import os
import yaml
import torch
device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')

##########
# Loader #
##########

def create_loader(load_dict=None, train_dataset=None, val_dataset=None, top_pks=100, batch_size=100):

    from loaders.loader_hf import LoaderHF
    from copy import deepcopy
    
    if load_dict is None:
        with open("/global/home/lapj/foundation/yaml/datasets.yaml", 'r') as stream:
            load_dict = yaml.safe_load(stream)['loader']
        load_dict['top_pks'] = top_pks
        load_dict['batch_size'] = batch_size
    if val_dataset is not None:
        load_dict['dataset_path']['val'] = val_dataset
    L = LoaderHF(**load_dict)

    return L

#########
# Model #
#########

# Peptide-encoder pretraining tasks (input is the peptide sequence, not a
# spectrum). Defined in tasks/base_task.py.
from tasks.base_task import PEPTIDE_TASKS

def _load_yaml(directory, name):
    with open(os.path.join(directory, "yaml", name), 'r') as stream:
        return yaml.safe_load(stream)

def is_peptide_model(directory):
    if 'esm' in directory:
        return True
    """True if the saved experiment pretrained a peptide encoder, decided the
    same way as PretrainModel.py: by the tasks listed in yaml/config.yaml."""
    tasks = _load_yaml(directory, "config.yaml")['tasks'] or []
    return any(task in PEPTIDE_TASKS for task in tasks)

def load_dictionary(directory):
    """Residue -> token dictionary built exactly like LoaderHF.amod_dic, using
    the dictionary_path saved with the experiment."""
    dictionary_path = _load_yaml(directory, "datasets.yaml")['loader']['dictionary_path']
    amod_dic = {line.split('\t')[0]: m for m, line in enumerate(open(dictionary_path))}
    amod_dic['X'] = len(amod_dic)
    return amod_dic

def load_encoder(directory, vaemu=False, silent=False):
    """Load a saved encoder (spectrum or peptide, detected automatically).

    Returns (encoder, encoder_dict). For a peptide encoder, encoder_dict is the
    saved peptide_encoder_dict and the token dictionary is available as
    encoder.dictionary (includes the '<MASK>' token)."""

    import utils as U
    if 'esm' in directory:
        directory_ = "/global/hdd/compms01/foundation/saved_models/2026-12-09_14-08-30"
        amod_dict = load_dictionary(directory_)
        from models.esm2_encoder import ESM2Encoder
        encoder = ESM2Encoder(amod_dict, max_length=40, model_name=directory)
        encoder.eval()
        return encoder, {'amod_dict': encoder.dictionary}

    # Load the right encoder model
    main_config = _load_yaml(directory, "config.yaml")
    TASKS = main_config['tasks'] # shorthand
    mconf = _load_yaml(directory, "models.yaml")
    IS_PEPTIDE = is_peptide_model(directory)
    if IS_PEPTIDE:
        from models.peptide_encoder import SimCSEEncoder, PepAREncoder, MS2Encoder
        if not silent: print("Using Peptide encoder")
        
        encoder_dict = mconf['peptide_encoder_dict']
        amod_dict = load_dictionary(directory)
        if 'PepAR' in TASKS:
            encoder_dict['class_token'] = False
            encoder = PepAREncoder(amod_dict, **encoder_dict)
        elif 'PepMS2' in TASKS or 'PepMS2FP' in TASKS:
            encoder_dict['use_charge']=True
            encoder = MS2Encoder(amod_dict, **encoder_dict)
        else:
            encoder = SimCSEEncoder(amod_dict, **encoder_dict)
        dictionary = encoder.dictionary
    else:
        from models.encoder import Encoder
        if not silent: print("Using user encoder")
        encoder_dict = mconf['encoder_dict']
        encoder = Encoder(**encoder_dict)
        dictionary = None
    encoder.to(device)
    if not silent: print(f"Total encoder parameters: {encoder.total_params():,}")

    # Restore weights
    if not silent: print("Loading previous experiment: ", end="")
    loadpath = os.path.join(directory, 'weights')
    enc_file_name = U.find_file('model_enc', loadpath)
    result = encoder.load_state_dict(torch.load(enc_file_name, map_location=device))
    if vaemu and (('VAE' in TASKS) or ('PepVAE' in TASKS)):
        TASK = 'PepVAE' if IS_PEPTIDE else 'VAE'
        if IS_PEPTIDE:
            from models.peptide_encoder import VAEMu
        else:
            from models.vae_decoder import VAEMu
        head = load_header(directory)
        fc = head.heads[TASK].fc
        encoder = VAEMu(encoder, fc)
    if not silent: print(result)
    encoder.eval()

    return encoder, {'model_dict': encoder_dict, 'amod_dict': dictionary}

def load_header(directory):
    import numpy as np
    from models.heads import Header
    import utils as U
    
    with open(os.path.join(directory, "yaml/config.yaml"), 'r') as stream:
        config = yaml.safe_load(stream)
    with open(os.path.join(directory, "yaml/models.yaml"), 'r') as stream:
        mconf = yaml.safe_load(stream)
    with open(os.path.join(directory, "yaml/tasks.yaml"), 'r') as stream:
        tc = yaml.safe_load(stream)

    header_dict = mconf['header_dict']
    # Set -ary tasks prediction classes
    header_dict['tasks']['NaryTask']['num_classes'] = tc['NaryTask']['buckets']
    header_dict['tasks']['VAE']['class_token_input'] = mconf['encoder_dict']['class_token']
    header_dict['tasks']['VAE']['output_dim'] = int(np.floor((tc['VAE']['mzlims'][1] - tc['VAE']['mzlims'][0]) / tc['VAE']['binsz']))
    header_dict['tasks']['JEPA']['out_units'] = mconf['encoder_dict']['running_units']
    if 'Data2Vec' in config['tasks']:
        mconf['encoder_dict']['masked'] = True
    peptide_model = is_peptide_model(directory)
    if 'PeptideMLM' in config['tasks']:
        # Predict real residues only: every token before the padding token 'X'
        header_dict['tasks']['PeptideMLM']['num_classes'] = load_dictionary(directory)['X']
    if 'PepAR' in config['tasks']:
        # X + <EOS> + <SOS>
        header_dict['tasks']['PepAR']['num_classes'] = L.amod_dic['X'] + 3
        mconf['peptide_encoder_dict']['class_token'] = False
    if 'PepVAE' in config['tasks']:
        # Predict real residues + padding/stop token 'X'
        header_dict['tasks']['PepVAE']['num_classes'] = load_dictionary(directory)['X'] + 1

    header_dict = {task: header_dict['tasks'][task] or {} for task in config['tasks']}
    header_dict['in_units'] = (
        mconf['peptide_encoder_dict']['running_units'] if peptide_model else
        mconf['encoder_dict']['running_units']
    )
    header = Header(header_dict, lr=1e-7)
    for task in header.heads.keys(): header.heads[task].to(device)

    loadpath = os.path.join(directory, 'weights')
    for task in config['tasks']:
        try:
            head_file_name = U.find_file(task, loadpath)
            header.heads[task].load_state_dict(torch.load(head_file_name, map_location=device))
            # ASSUMPTION: header optimizers follow name convention
        except:
            print(f"Weights for {task} task not found")

    return header

def load_tasks(directory):
    import tasks
    import importlib
    import inspect
    import pkgutil
    import inspect

    with open(os.path.join(directory, "yaml/config.yaml"), 'r') as stream:
        config = yaml.safe_load(stream)
    with open(os.path.join(directory, "yaml/tasks.yaml"), 'r') as stream:
        tc = yaml.safe_load(stream)

    classes_dict = {}
    # Iterate over all modules inside the tasks directory
    for _, module_name, is_pkg in pkgutil.iter_modules(tasks.__path__):
        if not is_pkg:
            # Dynamically import the module
            full_module_name = f"{tasks.__name__}.{module_name}"
            module = importlib.import_module(full_module_name)
            # Extract all classes defined directly within that module
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if obj.__module__ == full_module_name:
                    classes_dict[name] = obj

    def local_variables_to_dict(task_name):
        sig = inspect.signature(task_name).parameters.keys()
        return

    T = {}
    for task in config['tasks']:
        T_ = classes_dict[task]
        # Next 3 lines: if you have an argument for the task __init__ that is a variable in the main function
        sig = inspect.signature(T_).parameters.keys()
        local_variables = dir()
        local_variables = {key: eval(key) for key in sig if key in local_variables}
        # Create thte task
        T[task] = T_(**(tc[task] | local_variables))

    return T

if __name__ == '__main__':
    L = create_loader(val_dataset="/global/hdd/compms01/foundation/retrieval/alfreds_val.parquet")
    print(next(iter(L.dataloader['val'])))
    #encoder, mconf = load_encoder("/global/hdd/compms01/foundation/saved_models/2026-10-01_05-53-37")
    encoder, mconf = load_encoder("../save/2026-12-01_07-50-08")
    print()
