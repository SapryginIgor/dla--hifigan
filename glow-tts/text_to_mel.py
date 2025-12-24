import matplotlib.pyplot as plt
import IPython.display as ipd

import sys
sys.path.append('./waveglow/')

import librosa
import numpy as np
import os
import glob
import json

import torch
from text import text_to_sequence, cmudict
from text.symbols import symbols
import commons
import attentions
import modules
import models
import utils
import argparse


if __name__ == '__main__':
    # load WaveGlow
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_mel_path', type=str, default='../test_mel_files/output_mel.pt')
    args = parser.parse_args()
    waveglow_path = './waveglow/waveglow_256channels_ljs_v3.pt' # or change to the latest version of the pretrained WaveGlow.
    waveglow = torch.load(waveglow_path, map_location=torch.device('cpu'))['model']
    waveglow = waveglow.remove_weightnorm(waveglow)
    _ = waveglow.cpu().eval()
    hps = utils.get_hparams_from_file("./configs/base.json")
    checkpoint_path = "pretrained.pth"

    model = models.FlowGenerator(
        len(symbols) + getattr(hps.data, "add_blank", False),
        out_channels=hps.data.n_mel_channels,
        **hps.model).to("cpu")

    utils.load_checkpoint(checkpoint_path, model)
    model.decoder.store_inverse() # do not calcuate jacobians for fast decoding
    _ = model.eval()

    cmu_dict = cmudict.CMUDict(hps.data.cmudict_path)

    # normalizing & type casting
    def normalize_audio(x, max_wav_value=hps.data.max_wav_value):
        return np.clip((x / np.abs(x).max()) * max_wav_value, -32768, 32767).astype("int16")
    
    tst_stn = input("Type your text: ")

    if getattr(hps.data, "add_blank", False):
        text_norm = text_to_sequence(tst_stn.strip(), ['english_cleaners'], cmu_dict)
        text_norm = commons.intersperse(text_norm, len(symbols))
    else: # If not using "add_blank" option during training, adding spaces at the beginning and the end of utterance improves quality
        tst_stn = " " + tst_stn.strip() + " "
        text_norm = text_to_sequence(tst_stn.strip(), ['english_cleaners'], cmu_dict)
    sequence = np.array(text_norm)[None, :]
    # print("".join([symbols[c] if c < len(symbols) else "<BNK>" for c in sequence[0]]))
    x_tst = torch.autograd.Variable(torch.from_numpy(sequence)).cpu().long()
    x_tst_lengths = torch.tensor([x_tst.shape[1]]).cpu()
    with torch.no_grad():
        noise_scale = .667
        length_scale = 1.0
        (y_gen_tst, *_), *_, (attn_gen, *_) = model(x_tst, x_tst_lengths, gen=True, noise_scale=noise_scale, length_scale=length_scale)
    with open(args.output_mel_path, 'wb') as f:
        torch.save(y_gen_tst, f)