import copy
import logging
import os

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger('harnet')

DTYPE = torch.float32


def get_activation(name):
    if name is None or name == 'linear':
        return None
    name_lower = name.lower()
    activations = {
        'relu': F.relu,
        'tanh': torch.tanh,
        'sigmoid': torch.sigmoid,
        'elu': F.elu,
        'leaky_relu': F.leaky_relu,
        'softplus': F.softplus,
        'gelu': F.gelu,
        'selu': F.selu,
    }
    if name_lower not in activations:
        raise ValueError(f"Unsupported activation: {name}")
    return activations[name_lower]


def get_optimizer(name, parameters, lr):
    name_lower = name.lower()
    optimizers = {
        'adam': torch.optim.Adam,
        'sgd': torch.optim.SGD,
        'rmsprop': torch.optim.RMSprop,
        'adamw': torch.optim.AdamW,
        'adagrad': torch.optim.Adagrad,
        'adadelta': torch.optim.Adadelta,
        'adamax': torch.optim.Adamax,
        'nadam': torch.optim.NAdam,
    }
    if name_lower not in optimizers:
        raise ValueError(f"Unsupported optimizer: {name}")
    return optimizers[name_lower](parameters, lr=lr)


class CausalConv1d(nn.Module):
    """1D causal convolution operating on channels-last [B, T, C] tensors."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True, activation=None):
        super(CausalConv1d, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            bias=bias,
        )
        self.activation = get_activation(activation)

    def forward(self, x):
        # Convert [B, T, C] -> [B, C, T] for Conv1d, apply left-only causal padding
        x = x.transpose(1, 2)
        if self.padding > 0:
            x = F.pad(x, (self.padding, 0))
        x = self.conv(x)
        if self.activation is not None:
            x = self.activation(x)
        return x.transpose(1, 2)


def scaler_from_cfg(cfg):
    if cfg.scaler == "MinMax":
        return MinMaxScaler(cfg.scaler_min, cfg.scaler_max)
    elif cfg.scaler == "Log":
        return LogScaler()
    elif cfg.scaler == "LogMinMax":
        return LogMinMaxScaler(cfg.scaler_min, cfg.scaler_max)
    elif cfg.scaler == "None":
        return NoneScaler()
    else:
        logging.warning(f"Scaler {cfg.scaler} unknown. Using NoScaler.")
        return NoneScaler()


def get_HARSVJ_baseline_fit(lags, baseline_fit, ts_norm, idx_range_train):
    harsvj = HARSVJ(lags, baseline_fit)
    harsvj.fit(ts_norm.values[idx_range_train[0] - harsvj.max_lag:idx_range_train[1], :])
    return harsvj.coeffs


def get_HAR_baseline_fit(lags, baseline_fit, ts_norm, idx_range_train):
    har = HAR(lags, baseline_fit)
    har.fit(ts_norm.values[idx_range_train[0] - har.max_lag:idx_range_train[1], :])
    return har.coeffs


def model_from_cfg(cfg, ts_norm, scaler, idx_range_train):
    clip_value = scaler.transform(
        0.5 * scaler.inverse_transform(np.min(ts_norm.values[idx_range_train[0]:idx_range_train[1], 0])))
    if cfg.model == "HAR":
        model = HAR(cfg.lags, cfg.baseline_fit, clip_value)
    elif cfg.model == "HARSVJ":
        model = HARSVJ(cfg.lags, cfg.baseline_fit, clip_value)
    elif cfg.model == "HARNet":
        regr_coeffs = get_HAR_baseline_fit(cfg.lags, cfg.baseline_fit, ts_norm, idx_range_train)
        model = HARNet(cfg.filters_dconv, cfg.use_bias_dconv, cfg.activation_dconv, cfg.lags, regr_coeffs, clip_value)
    elif cfg.model == "HARNetSVJ":
        regr_coeffs = get_HARSVJ_baseline_fit(cfg.lags, cfg.baseline_fit, ts_norm, idx_range_train)
        model = HARNetSVJ(cfg.filters_dconv, cfg.use_bias_dconv, cfg.activation_dconv, cfg.lags, regr_coeffs,
                          clip_value)
    elif cfg.model == "NaiveAvg":
        model = NaiveAverage()
    else:
        logging.error(f"Model {cfg.model} unknown.")
        return None
    return model


def nan(shape):
    ar = np.empty(shape)
    ar[:] = np.nan
    return ar


def get_avg_ts(ts, n_avg):
    ts_ret = nan(len(ts))
    for k in range(n_avg - 1, len(ts)):
        ts_ret[k] = np.sum(ts[k - n_avg + 1:k + 1]) / n_avg
    return ts_ret


class RVPredModel(nn.Module):
    def __init__(self):
        super(RVPredModel, self).__init__()

    @property
    def channels_out(self):
        return 1

    @property
    def channels_in(self):
        return 1

    @property
    def is_torch_model(self):
        return True

    def vola_from_pred(self, inp_ts, pred):
        return pred

    def get_inp_ts(self, ts):
        return torch.tensor(ts, dtype=DTYPE).reshape(1, len(ts[:, 0]), -1)

    def labels_from_inp_ts(self, inp_ts, idx_range):
        return inp_ts[:, idx_range[0]:idx_range[1], 0:1]

    def random_batch_generator(self, ts, idx_range_train, label_length, batch_size, steps_per_epoch, valid_idxs,
                               weights, dtype=DTYPE):
        def generator(training=False):
            for k in range(steps_per_epoch):
                x = []
                y = []
                w = []
                for k2 in range(batch_size):
                    idx = -1
                    while idx < idx_range_train[0] or idx > idx_range_train[1] - label_length:
                        idx = valid_idxs[np.random.randint(0, len(valid_idxs))]
                    x.append(ts[:, idx - self.max_lag:idx + label_length - 1, :])
                    y.append(self.labels_from_inp_ts(ts, [idx, idx + label_length]))
                    w.append(weights[:, idx - idx_range_train[0]:idx + label_length - idx_range_train[0], 0:1])
                x = torch.cat(x, dim=0).to(dtype=dtype)
                y = torch.cat(y, dim=0).to(dtype=dtype)
                w = torch.cat(w, dim=0).to(dtype=dtype)
                yield x, y, w

        return generator


class NaiveAverage(object):

    def __init__(self, n_avg):
        self.n_avg = n_avg

    @property
    def max_lag(self):
        return self.n_avg

    def predict(self, ts):
        return get_avg_ts(ts, self.n_avg)[self.max_lag - 1:]

    def fit(self, ts):
        pass

    def save_weights(self, path):
        pass


class HAR(object):
    def __init__(self, lags, fit_method='OLS', clip_value=0.0):
        self.lags = lags
        self.fit_method = fit_method
        self.clip_value = clip_value

    def get_X(self, ts):
        X = np.zeros([len(ts) - self.max_lag + 1, len(self.lags) + 1])
        ts_avgs = np.array([get_avg_ts(ts, lag) for lag in self.lags])

        for k in range(np.shape(X)[0]):
            X[k, 0] = 1
            X[k, 1:] = ts_avgs[:, k + self.max_lag - 1]
        return X

    def get_linear_system_fit(self, ts):
        y = ts[self.max_lag:, 0]
        X = self.get_X(ts[:-1, 0])
        return X, y

    def fit(self, ts):
        X, y = self.get_linear_system_fit(ts)
        self.lm = LinearRegression(fit_intercept=False).fit(X, y)
        if self.fit_method == 'WLS':
            weights = 1 / self.lm.predict(X)
        elif self.fit_method == 'OLS':
            weights = 1.0
        else:
            logging.warning(f"Baseline fit {self.fit_method} unknown. Using weights = 1.0.")
            weights = 1.0
        self.lm = LinearRegression(fit_intercept=False).fit(X, y, sample_weight=weights)

    def predict(self, ts):
        X = self.get_X(ts)
        return np.clip(self.lm.predict(X), a_min=self.clip_value, a_max=None)

    @property
    def max_lag(self):
        return np.max(self.lags)

    @property
    def coeffs(self):
        return self.lm.coef_

    @property
    def is_torch_model(self):
        return False

    def save(self, path):
        joblib.dump(self.lm, os.path.join(path, "lm.joblib"))
        np.save(os.path.join(path, "clipping_value.npy"), self.clip_value)

    def restore(self, path):
        self.lm = joblib.load(os.path.join(path, "lm.joblib"))
        self.clip_value = np.load(os.path.join(path, "clipping_value.npy"))


# 3 input channels
class HARSVJ(HAR):

    def __init__(self, lags, fit_method='OLS', clip_value=0.0):
        super(HARSVJ, self).__init__(lags, fit_method, clip_value)

    def get_linear_system_fit(self, ts):
        y = ts[self.max_lag:, 0]
        X = self.get_X(ts[:-1, :])
        return X, y

    def get_X(self, ts):
        # X = np.zeros([len(ts[:, 0]) - self.max_lag + 1, np.shape(ts)[1] + len(self.lags)] + 1)
        ts_avgs = []
        for k in range(np.shape(ts)[1] - 1):
            ts_avgs.append(np.array([get_avg_ts(ts[:, k], lag) for lag in self.lags]))
        X = np.transpose(np.concatenate(ts_avgs, 0))
        X = np.column_stack((X, ts[:, -1]))
        X = np.c_[np.ones(X.shape[0]), X]
        return X[self.max_lag - 1:, :]


class HARNet(RVPredModel):
    def __init__(self, filters_dconv, use_bias_dconv, activation_dconv, lags, regr_coeff, clip_value):
        super(HARNet, self).__init__()
        self.lags = lags
        self.register_buffer("clip_value", torch.tensor(float(clip_value), dtype=DTYPE))
        self.register_buffer("clip_max", torch.tensor(1000.0, dtype=DTYPE))
        self.har = HAR(lags)
        if np.any(np.array(self.lags)[1:] % np.array(self.lags)[:-1]):
            raise Exception('each lag must be a multiple of the previous one')
        self.coeffs = regr_coeff

        avg_layers = []
        first_layer = CausalConv1d(
            in_channels=1,
            out_channels=filters_dconv,
            kernel_size=self.lags[1],
            dilation=1,
            bias=use_bias_dconv,
            activation=activation_dconv,
        )
        nn.init.constant_(first_layer.conv.weight, 1.0 / self.lags[1])
        if first_layer.conv.bias is not None:
            nn.init.zeros_(first_layer.conv.bias)
        avg_layers.append(first_layer)

        for k in range(1, len(self.lags) - 1):
            layer = CausalConv1d(
                in_channels=1,
                out_channels=filters_dconv,
                kernel_size=int(self.lags[k + 1] / self.lags[k]),
                dilation=self.lags[k],
                bias=False,
                activation=activation_dconv,
            )
            nn.init.constant_(layer.conv.weight, self.lags[k] / self.lags[k + 1])
            avg_layers.append(layer)

        self.avg_layers = nn.ModuleList(avg_layers)

        in_features = 1 + 1 + filters_dconv * (len(self.lags) - 1)
        self.output_layer = nn.Linear(in_features, 1, bias=False)
        with torch.no_grad():
            self.output_layer.weight.copy_(torch.tensor(regr_coeff, dtype=DTYPE).reshape(1, -1))

    @property
    def max_lag(self):
        return np.max(self.lags)

    def forward(self, inputs):
        avgs = torch.cat([torch.ones_like(inputs), inputs], dim=-1)
        for avg_layer in self.avg_layers:
            avgs = torch.cat([avgs, avg_layer(inputs)], dim=-1)
            inputs = avgs[:, :, -1:]
        out = self.output_layer(avgs)[:, self.max_lag - 1:, :]
        return torch.minimum(torch.maximum(out, self.clip_value), self.clip_max)


def get_loss(name):
    name_lower = name.lower()
    if name_lower == 'qlike':
        def qlike(y_true, y_pred):
            ratio = y_true / y_pred
            return ratio - torch.log(ratio) - 1

        return qlike
    elif name_lower in ('mse', 'mean_squared_error'):
        def mse(y_true, y_pred):
            return (y_true - y_pred) ** 2

        return mse
    elif name_lower in ('mae', 'mean_absolute_error'):
        def mae(y_true, y_pred):
            return torch.abs(y_true - y_pred)

        return mae
    elif name_lower == 'huber':
        def huber(y_true, y_pred):
            return F.huber_loss(y_pred, y_true, reduction='none')

        return huber
    else:
        raise ValueError(f"Unsupported loss: {name}")


class HARNetSVJ(RVPredModel):
    def __init__(self, filters_dconv, use_bias_dconv, activation_dconv, lags, regr_coeff, clip_value):
        super(HARNetSVJ, self).__init__()
        self.lags = lags
        self.register_buffer("clip_value", torch.tensor(float(clip_value), dtype=DTYPE))
        self.register_buffer("clip_max", torch.tensor(1000.0, dtype=DTYPE))
        if np.any(np.array(self.lags)[1:] % np.array(self.lags)[:-1]):
            raise Exception('each lag must be a multiple of the previous one')
        self.coeffs = regr_coeff
        self.har = HARSVJ(lags)

        def init_avg_kernel(conv_layer):
            with torch.no_grad():
                weight = conv_layer.conv.weight  # (out_channels, in_channels, kernel_size)
                weight.zero_()
                l = weight.shape[2]
                weight[0, 0, :] = 1.0 / l
                weight[1, 1, :] = 1.0 / l
            if conv_layer.conv.bias is not None:
                nn.init.zeros_(conv_layer.conv.bias)

        avg_layers = []
        first_layer = CausalConv1d(
            in_channels=2,
            out_channels=filters_dconv,
            kernel_size=self.lags[1],
            dilation=1,
            bias=use_bias_dconv,
            activation=activation_dconv,
        )
        init_avg_kernel(first_layer)
        avg_layers.append(first_layer)

        for k in range(1, len(self.lags) - 1):
            layer = CausalConv1d(
                in_channels=2,
                out_channels=filters_dconv,
                kernel_size=int(self.lags[k + 1] / self.lags[k]),
                dilation=self.lags[k],
                bias=use_bias_dconv,
                activation=activation_dconv,
            )
            init_avg_kernel(layer)
            avg_layers.append(layer)

        self.avg_layers = nn.ModuleList(avg_layers)

        regr_coeff_mapping = np.array([0])
        rv_avgs_idxs = np.arange(1, len(self.lags) + 1)
        rsv_avgs_idxs = np.arange(len(self.lags) + 1, len(self.lags) * 2 + 1)
        regr_coeff_mapping = np.append(regr_coeff_mapping, np.c_[rv_avgs_idxs, rsv_avgs_idxs].flatten())
        regr_coeff_mapping = np.append(regr_coeff_mapping, len(regr_coeff) - 1)  # to include regr coeff for jumps
        mapped_coeffs = np.array([regr_coeff[k] for k in regr_coeff_mapping])

        self.output_layer = nn.Linear(len(mapped_coeffs), 1, bias=False)
        with torch.no_grad():
            self.output_layer.weight.copy_(torch.tensor(mapped_coeffs, dtype=DTYPE).reshape(1, -1))

    @property
    def max_lag(self):
        return np.max(self.lags)

    @property
    def channels_in(self):
        return 3

    def forward(self, inputs):
        jumps = inputs[:, :, -1:]
        inputs = inputs[:, :, :-1]
        ones = torch.ones((inputs.shape[0], inputs.shape[1], 1), dtype=inputs.dtype, device=inputs.device)
        avgs = torch.cat([ones, inputs], dim=-1)
        for avg_layer in self.avg_layers:
            avgs = torch.cat([avgs, avg_layer(inputs)], dim=-1)
            inputs = avgs[:, :, -2:]
        out = self.output_layer(torch.cat([avgs, jumps], dim=-1))[:, self.max_lag - 1:, :]
        return torch.minimum(torch.maximum(out, self.clip_value), self.clip_max)


def get_pred(model, scaler, ts, pred_range=None):
    if pred_range is None:
        pred_range = [model.max_lag, len(ts[:, 0])]

    ts_norm = scaler.fit_transform(ts)
    target = ts[pred_range[0]:pred_range[1], 0]
    target_norm = ts_norm[pred_range[0]:pred_range[1], 0]
    if model.is_torch_model:
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            ts_norm_in = model.get_inp_ts(ts_norm).to(device)
            ts_in_slice = ts_norm_in[:, pred_range[0] - model.max_lag:pred_range[1] - 1, :]
            ts_norm_pred_raw_t = model(ts_in_slice)
            ts_norm_pred = model.vola_from_pred(ts_in_slice, ts_norm_pred_raw_t).detach().cpu().numpy().flatten()
            ts_norm_pred_raw = ts_norm_pred_raw_t.detach().cpu().numpy()
            target_norm_raw = model.labels_from_inp_ts(ts_norm_in, pred_range).detach().cpu().numpy()
        if was_training:
            model.train()
    else:
        ts_norm_in = ts_norm[pred_range[0] - model.max_lag:pred_range[1] - 1, :]
        ts_norm_pred = model.predict(ts_norm_in)
        ts_norm_pred_raw = ts_norm_pred
        target_norm_raw = target_norm
    ts_pred = scaler.inverse_transform(ts_norm_pred)
    return ts_pred, ts_norm_pred, ts_norm_pred_raw, target, target_norm, target_norm_raw, pred_range


def get_model_metrics(model, scaler, ts, idx_range, loss=None, prefix=""):
    ts = ts[idx_range[0] - model.max_lag:idx_range[1], :]
    ts_pred, ts_norm_pred, ts_norm_pred_raw, target, target_norm, target_norm_raw, pred_range = get_pred(model, scaler,
                                                                                                         ts)
    return_dict = {}
    ratio = np.divide(target, ts_pred)
    ratio_norm = np.divide(target_norm, ts_norm_pred)
    return_dict[prefix + "_MAE"] = np.mean(np.abs(ts_pred - target))
    return_dict[prefix + "_MSE"] = np.mean(np.square(ts_pred - target))
    return_dict[prefix + "_QLIKE"] = np.mean(ratio - np.log(ratio) - 1)
    return_dict[prefix + "_norm_MAE"] = np.mean(np.abs(ts_norm_pred - target_norm))
    return_dict[prefix + "_norm_MSE"] = np.mean(np.square(ts_norm_pred - target_norm))
    return_dict[prefix + "_norm_QLIKE"] = np.mean(ratio_norm - np.log(ratio_norm) - 1)

    if loss is not None:
        return_dict[prefix + "loss"] = torch.mean(
            loss(
                torch.as_tensor(target_norm_raw, dtype=DTYPE),
                torch.as_tensor(ts_norm_pred_raw, dtype=DTYPE),
            )
        ).item()
    return return_dict


class MinMaxScaler:
    def __init__(self, min, max):
        self.min = min
        self.max = max

    def transform(self, ts):
        return np.divide(ts - self.min, self.max - self.min)

    def fit_transform(self, ts):
        return self.transform(ts)

    def inverse_transform(self, ts):
        return np.multiply(ts, self.max - self.min) + self.min


class LogMinMaxScaler:
    def __init__(self, min, max):
        self.mm_scaler = MinMaxScaler(min, max)

    def transform(self, ts):
        return self.mm_scaler.transform(np.log(ts))

    def fit_transform(self, ts):
        return self.transform(ts)

    def inverse_transform(self, ts):
        return np.exp(self.mm_scaler.inverse_transform(ts))


class NoneScaler:
    def __init__(self):
        pass

    def transform(self, ts):
        return ts

    def fit_transform(self, ts):
        return self.transform(ts)

    def inverse_transform(self, ts):
        return ts


class LogScaler:
    def __init__(self):
        pass

    def transform(self, ts):
        return np.log(ts)

    def fit_transform(self, ts):
        return self.transform(ts)

    def inverse_transform(self, ts):
        return np.exp(ts)


class MetricCallback:
    def __init__(self, model, ts, idx_range_train, idx_range_val, scaler, tb_path,
                 loss_fn=None, save_best_weights=None, writer=None):
        self.model = model
        self.ts = ts
        self.idx_range_train = idx_range_train
        self.idx_range_val = idx_range_val
        self.scaler = scaler
        self.tb_path = tb_path
        self.loss_fn = loss_fn
        self._owns_writer = writer is None
        self.writer = writer if writer is not None else SummaryWriter(log_dir=tb_path)
        self.best_weights = None
        self.best_loss = np.inf
        self.best_epoch = 0
        self.save_best_weights = save_best_weights

    def on_epoch_begin(self, epoch, history):
        metric_dict_train = get_model_metrics(self.model, self.scaler, self.ts, self.idx_range_train,
                                              loss=self.loss_fn, prefix="train_")
        metric_dict_val = get_model_metrics(self.model, self.scaler, self.ts, self.idx_range_val,
                                            loss=self.loss_fn, prefix="test_")

        metric_dict = {**metric_dict_train, **metric_dict_val}

        if self.save_best_weights in metric_dict.keys():
            if metric_dict[self.save_best_weights] < self.best_loss:
                self.best_loss = metric_dict[self.save_best_weights]
                self.best_weights = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch

        for key in metric_dict:
            self.writer.add_scalar(key, metric_dict[key], global_step=epoch)
        self.writer.flush()

        for k, v in metric_dict.items():
            history.setdefault(k, []).append(v)

    def on_train_end(self):
        if self.best_weights is not None:
            self.model.load_state_dict(self.best_weights)
            logger.debug(
                f"Train end: Set weights to epoch {self.best_epoch} with {self.save_best_weights} = {self.best_loss}.")

    def close(self):
        if self._owns_writer:
            self.writer.close()


class LRTensorBoard:
    def __init__(self, log_dir, optimizer, writer=None):
        self.optimizer = optimizer
        self._owns_writer = writer is None
        self.writer = writer if writer is not None else SummaryWriter(log_dir=log_dir)

    def on_epoch_end(self, epoch, logs=None, history=None):
        logs = logs or {}
        lr = self.optimizer.param_groups[0]['lr']
        logs['lr'] = lr
        for key, value in logs.items():
            self.writer.add_scalar(key, value, global_step=epoch)
            if history is not None:
                history.setdefault(key, []).append(value)

    def close(self):
        if self._owns_writer:
            self.writer.close()
