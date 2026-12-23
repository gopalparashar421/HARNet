#!/usr/bin/env python3
"""
HARNet CLI
"""

import argparse
import json
import logging
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from harnet.model import (
    LRTensorBoard,
    MetricCallback,
    get_loss,
    get_model_metrics,
    get_optimizer,
    model_from_cfg,
    scaler_from_cfg,
)
from harnet.util import HARNetCfg, get_MAN_data, year_range_to_idx_range

pd.options.display.float_format = '{:,e}'.format
pd.options.display.width = 0


def main():
    # parse command line
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg", default="config.in", nargs='?',
                        help="Base configuration file to use (e.g. config.in). Must be a JSON-file of a config-dict. The used configuration is a combination of defaults set in util.py and parameters set in this file.")
    args = parser.parse_args()

    # load configuration
    cfg = HARNetCfg()
    if os.path.exists(args.cfg):
        with open(args.cfg) as f:
            cfg_in = json.load(f)
        for key in cfg_in:
            setattr(cfg, key, cfg_in[key])

    exp_name = os.path.splitext(os.path.basename(args.cfg))[0]
    logger = logging.getLogger('harnet')

    logger.info(f"Initializing experiment {exp_name}: {cfg.epochs} ...")
    logger.debug(json.dumps(asdict(cfg), indent=4))

    save_path_curr = os.path.join(cfg.save_path, exp_name)
    tb_path_curr = os.path.join(cfg.tb_path, exp_name)

    if not os.path.exists(Path(cfg.save_path)):
        os.makedirs(Path(cfg.save_path))

    if not os.path.exists(Path(save_path_curr)):
        os.makedirs(Path(save_path_curr))

    # save full config
    with open(os.path.join(save_path_curr, "cfg_full.in"), 'w') as f:
        json.dump(asdict(cfg), f, indent=4)

    # copy original config file
    shutil.copyfile(args.cfg, os.path.join(save_path_curr, os.path.basename(args.cfg)))

    # load data
    ts = get_MAN_data(cfg.path_MAN, cfg.asset, cfg.include_sv)

    if cfg.include_sv and "log" in cfg.scaler.lower():
        ts.iloc[:, -1] = (1 + ts.values[:, -1] / ts.values[:, 0])

    # normalize input time series
    scaler = scaler_from_cfg(cfg)
    ts_norm = pd.DataFrame(data=scaler.fit_transform(ts.to_numpy()), index=ts.index)

    # create train datasets
    year_range_train = [cfg.start_year_train, cfg.start_year_train + cfg.n_years_train]
    year_range_test = [cfg.start_year_train + cfg.n_years_train,
                       cfg.start_year_train + cfg.n_years_train + cfg.n_years_test]

    idx_range_train = year_range_to_idx_range(ts_norm, year_range_train)
    idx_range_test = year_range_to_idx_range(ts_norm, year_range_test)

    # init model
    model = model_from_cfg(cfg, ts_norm, scaler, idx_range_train)

    # fit model
    if not model.is_torch_model:
        print(f"\n-- Fitting {exp_name}... --")
        model.fit(ts_norm.values[idx_range_train[0] - model.max_lag:idx_range_train[1], :])
        model.save(save_path_curr)
    else:
        print(f"\n-- Fitting {exp_name} with {cfg.epochs} epochs... --")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        optimizer = get_optimizer(cfg.optimizer, model.parameters(), lr=cfg.learning_rate)
        loss_fn = get_loss(cfg.loss)

        ts_norm_in = model.get_inp_ts(ts_norm.values).to(device)

        writer = SummaryWriter(log_dir=tb_path_curr)
        lr_callback = LRTensorBoard(log_dir=tb_path_curr, optimizer=optimizer, writer=writer)
        metric_callback = MetricCallback(
            model,
            ts.to_numpy(),
            idx_range_train,
            idx_range_test,
            scaler,
            tb_path_curr,
            loss_fn=loss_fn,
            save_best_weights=cfg.save_best_weights,
            writer=writer,
        )

        with torch.no_grad():
            if cfg.baseline_fit == 'WLS':
                model.eval()
                weights = 1.0 / model(
                    ts_norm_in[:, idx_range_train[0] - model.max_lag:idx_range_train[1] - 1, :]
                )
                weights = weights.detach()
            else:
                weights = torch.ones_like(ts_norm_in[:, idx_range_train[0]:idx_range_train[1], :])

        valid_batch_gen_idxs = list(
            range(idx_range_train[0] + model.max_lag, idx_range_train[1] - cfg.label_length + 1))
        batch_gen = model.random_batch_generator(
            ts_norm_in[:, :idx_range_train[1], :],
            idx_range_train,
            cfg.label_length,
            cfg.batch_size,
            cfg.steps_per_epoch,
            valid_batch_gen_idxs,
            weights,
        )

        history = {}
        try:
            for epoch in range(cfg.epochs):
                metric_callback.on_epoch_begin(epoch, history)

                model.train()
                epoch_loss = 0.0
                num_steps = 0
                for x_batch, y_batch, w_batch in batch_gen(training=True):
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device)
                    w_batch = w_batch.to(device)

                    optimizer.zero_grad()
                    y_pred = model(x_batch)
                    loss = torch.mean(loss_fn(y_batch, y_pred) * w_batch)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    num_steps += 1

                avg_loss = epoch_loss / max(num_steps, 1)
                lr_callback.on_epoch_end(epoch, logs={'loss': avg_loss}, history=history)

                if cfg.verbose and (epoch == 0 or (epoch + 1) % max(cfg.epochs // 10, 1) == 0 or epoch + 1 == cfg.epochs):
                    print(f"Epoch {epoch + 1}/{cfg.epochs} - loss: {avg_loss:.6e}")

            metric_callback.on_train_end()
        finally:
            writer.close()

        torch.save(model.state_dict(), os.path.join(save_path_curr, "model_params.pt"))
        pd.DataFrame.from_dict(history).to_csv(os.path.join(save_path_curr, 'metrics_history.csv'), index=False)

    metrics_train = get_model_metrics(model, scaler, ts.to_numpy(), idx_range_train, prefix='train')
    df_metrics_train = pd.DataFrame(metrics_train, index=[cfg.model])
    metrics_test = get_model_metrics(model, scaler, ts.to_numpy(), idx_range_test, prefix='test')
    df_metrics_test = pd.DataFrame(metrics_test, index=[cfg.model])
    df_metrics = pd.concat([df_metrics_train, df_metrics_test], axis=1)
    print("")
    print(df_metrics)
    df_metrics.to_csv(os.path.join(save_path_curr, "metrics.csv"))
    print(f"\n-- Experiment finished. Results were saved to {save_path_curr} --\n")
