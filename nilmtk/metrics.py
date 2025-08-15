"""Metrics to compare disaggregation performance against ground truth
data.

All metrics functions have the same interface.  Each function takes
`predictions` and `ground_truth` parameters.  Both of which are
nilmtk.MeterGroup objects.  Each function returns one of two types:
either a pd.Series or a single float.  Most functions return a
pd.Series where each index element is a meter instance int or a tuple
of ints for MeterGroups.

Notation
--------

Below is the notation used to mathematically define each metric.

:math:`T` - number of time slices.

:math:`t` - a time slice.

:math:`N` - number of appliances.

:math:`n` - an appliance.

:math:`y^{(n)}_t` -  ground truth power of appliance :math:`n` in time slice :math:`t`.

:math:`\\hat{y}^{(n)}_t` -  estimated power of appliance :math:`n` in time slice :math:`t`.

:math:`x^{(n)}_t` - ground truth state of appliance :math:`n` in time slice :math:`t`.

:math:`\\hat{x}^{(n)}_t` - estimated state of appliance :math:`n` in time slice :math:`t`.

Functions
---------

"""

import math
from typing import Callable, Optional
from warnings import warn

import numpy as np
import pandas as pd

from .electric import align_two_meters
from .metergroup import MeterGroup, iterate_through_submeters_of_two_metergroups


def error_in_assigned_energy(predictions, ground_truth):
    """Compute error in assigned energy.

    .. math::
        error^{(n)} =
        \\left | \\sum_t y^{(n)}_t - \\sum_t \\hat{y}^{(n)}_t \\right |

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    errors : pd.Series
        Each index is an meter instance int (or tuple for MeterGroups).
        Each value is the absolute error in assigned energy for that appliance,
        in kWh.
    """
    errors = {}
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        sections = pred_meter.good_sections()
        ground_truth_energy = ground_truth_meter.total_energy(sections=sections)
        predicted_energy = pred_meter.total_energy(sections=sections)
        errors[pred_meter.instance()] = np.abs(ground_truth_energy - predicted_energy)
    return pd.Series(errors)


def fraction_energy_assigned_correctly(predictions, ground_truth):
    """Compute fraction of energy assigned correctly

    .. math::
        fraction =
        \\sum_n min \\left (
        \\frac{\\sum_n y}{\\sum_{n,t} y},
        \\frac{\\sum_n \\hat{y}}{\\sum_{n,t} \\hat{y}}
        \\right )

    Ignores distinction between different AC types, instead if there are
    multiple AC types for each meter then we just take the max value across
    the AC types.

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    fraction : float in the range [0,1]
        Fraction of Energy Correctly Assigned.
    """

    predictions_submeters = MeterGroup(meters=predictions.submeters().meters)
    ground_truth_submeters = MeterGroup(meters=ground_truth.submeters().meters)

    fraction_per_meter_predictions = predictions_submeters.fraction_per_meter()
    fraction_per_meter_ground_truth = ground_truth_submeters.fraction_per_meter()

    fraction_per_meter_ground_truth.index = fraction_per_meter_ground_truth.index.map(
        lambda meter: meter.instance
    )
    fraction_per_meter_predictions.index = fraction_per_meter_predictions.index.map(
        lambda meter: meter.instance
    )

    fraction = 0
    for meter_instance in predictions_submeters.instance():
        fraction += min(
            fraction_per_meter_ground_truth[meter_instance],
            fraction_per_meter_predictions[meter_instance],
        )
    return fraction


def mean_normalized_error_power(predictions, ground_truth):
    """Compute mean normalized error in assigned power

    .. math::
        error^{(n)} =
        \\frac
        { \\sum_t {\\left | y_t^{(n)} - \\hat{y}_t^{(n)} \\right |} }
        { \\sum_t y_t^{(n)} }

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    mne : pd.Series
        Each index is an meter instance int (or tuple for MeterGroups).
        Each value is the MNE for that appliance.
    """

    mne = {}
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        total_abs_diff = 0.0
        sum_of_ground_truth_power = 0.0
        for aligned_meters_chunk in align_two_meters(pred_meter, ground_truth_meter):
            diff = aligned_meters_chunk.iloc[:, 0] - aligned_meters_chunk.iloc[:, 1]
            total_abs_diff += sum(abs(diff.dropna()))
            sum_of_ground_truth_power += aligned_meters_chunk.iloc[:, 1].sum()

        mne[pred_meter.instance()] = total_abs_diff / sum_of_ground_truth_power

    return pd.Series(mne)


def rms_error_power(predictions, ground_truth):
    """Compute RMS error in assigned power

    .. math::
            error^{(n)} = \\sqrt{ \\frac{1}{T} \\sum_t{ \\left ( y_t - \\hat{y}_t \\right )^2 } }

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    error : pd.Series
        Each index is an meter instance int (or tuple for MeterGroups).
        Each value is the RMS error in predicted power for that appliance.
    """

    error = {}

    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        sum_of_squared_diff = 0.0
        n_samples = 0
        for aligned_meters_chunk in align_two_meters(pred_meter, ground_truth_meter):
            diff = aligned_meters_chunk.iloc[:, 0] - aligned_meters_chunk.iloc[:, 1]
            diff.dropna(inplace=True)
            sum_of_squared_diff += (diff**2).sum()
            n_samples += len(diff)

        error[pred_meter.instance()] = math.sqrt(sum_of_squared_diff / n_samples)

    return pd.Series(error)


def f1_score(predictions, ground_truth):
    """Compute F1 scores.

    .. math::
        F_{score}^{(n)} = \\frac
            {2 * Precision * Recall}
            {Precision + Recall}

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    f1_scores : pd.Series
        Each index is an meter instance int (or tuple for MeterGroups).
        Each value is the F1 score for that appliance.  If there are multiple
        chunks then the value is the weighted mean of the F1 score for
        each chunk.
    """
    # If we import sklearn at top of file then sphinx breaks.
    from sklearn.metrics import f1_score as sklearn_f1_score

    f1_scores = {}
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        scores_for_meter = pd.DataFrame(columns=["score", "num_samples"])
        aligned_meters = align_two_meters(pred_meter, ground_truth_meter, "when_on")
        for aligned_states_chunk in aligned_meters:
            aligned_states_chunk.dropna(inplace=True)
            aligned_states_chunk = aligned_states_chunk.astype(int)
            score = sklearn_f1_score(
                aligned_states_chunk.iloc[:, 0], aligned_states_chunk.iloc[:, 1]
            )
            new_row = pd.DataFrame(
                [{"score": score, "num_samples": len(aligned_states_chunk)}]
            )
            scores_for_meter = pd.concat([scores_for_meter, new_row], ignore_index=True)

        # Calculate weighted mean
        num_samples = scores_for_meter["num_samples"].sum()
        if num_samples > 0:
            scores_for_meter["proportion"] = (
                scores_for_meter["num_samples"] / num_samples
            )
            avg_score = (
                scores_for_meter["score"] * scores_for_meter["proportion"]
            ).sum()
        else:
            warn(
                "No aligned samples when calculating F1-score for prediction"
                " meter {} and ground truth meter {}.".format(
                    pred_meter, ground_truth_meter
                )
            )
            avg_score = np.NaN
        f1_scores[pred_meter.instance()] = avg_score

    return pd.Series(f1_scores)


def sum_absolute_error(predictions, ground_truth):
    """Compute the sum of absolute error (SAE) for each appliance.

    The SAE is defined in the NILM literature as the normalised absolute
    difference between the actual energy consumed and the predicted
    energy consumed for an appliance【459102480518500†L2306-L2311】.
    Mathematically,

    .. math::
        SAE^{(n)} = \frac{\left| \sum_t y_t^{(n)} - \sum_t \hat{y}_t^{(n)} \right|}{\sum_t y_t^{(n)}}

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    pd.Series
        A Series indexed by meter instance where each value is the SAE for
        that appliance.  If the ground truth energy for an appliance is zero,
        the corresponding SAE is returned as NaN to avoid division by zero.
    """
    sae = {}
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        sections = pred_meter.good_sections()
        gt_energy = ground_truth_meter.total_energy(sections=sections)
        pred_energy = pred_meter.total_energy(sections=sections)
        if gt_energy == 0:
            sae_value = np.nan
        else:
            sae_value = abs(gt_energy - pred_energy) / gt_energy
        sae[pred_meter.instance()] = sae_value
    return pd.Series(sae)


def disaggregation_error(predictions, ground_truth):
    """Compute the disaggregation error (DE).

    The disaggregation error provides a single scalar measure of the
    discrepancy between the predicted and ground‑truth power across all
    appliances.  It is defined as half of the squared L2 norm of the
    error aggregated over all appliances and time steps【459102480518500†L2360-L2367】:

    .. math::
        DE = \sum_{n=1}^N \frac{1}{2} \left\| y^{(n)} - \hat{y}^{(n)} \right\|_2^2

    where :math:`y^{(n)}` and :math:`\hat{y}^{(n)}` are vectors of ground
    truth and predicted power for appliance :math:`n` over time.

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    float
        The total disaggregation error.  A lower value indicates a
        better disaggregation performance.
    """
    total_error = 0.0
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        sum_sq_diff = 0.0
        for aligned_meters_chunk in align_two_meters(pred_meter, ground_truth_meter):
            diff = aligned_meters_chunk.iloc[:, 0] - aligned_meters_chunk.iloc[:, 1]
            diff.dropna(inplace=True)
            sum_sq_diff += (diff**2).sum()
        # accumulate half of the squared L2 norm
        total_error += 0.5 * sum_sq_diff
    return total_error


def estimation_accuracy(predictions, ground_truth):
    """Compute the estimation accuracy (EACC) over all appliances.

    Estimation accuracy is a normalised metric that maps the aggregate
    absolute prediction error to an accuracy score【459102480518500†L2338-L2346】.  It is defined as:

    .. math::
        EACC = 1 - \frac{\sum_{t=1}^T \sum_{n=1}^N |y_t^{(n)} - \hat{y}_t^{(n)}|}{2 \sum_{t=1}^T \sum_{n=1}^N |y_t^{(n)}|}

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    float
        The estimation accuracy across all appliances.  Values close to 1
        indicate high accuracy, while values close to 0 indicate poor
        performance.  If no ground truth energy is present the metric
        returns NaN.
    """
    total_abs_diff = 0.0
    sum_gt_abs = 0.0
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        for aligned_meters_chunk in align_two_meters(pred_meter, ground_truth_meter):
            diff = aligned_meters_chunk.iloc[:, 0] - aligned_meters_chunk.iloc[:, 1]
            diff.dropna(inplace=True)
            total_abs_diff += abs(diff).sum()
            sum_gt_abs += abs(aligned_meters_chunk.iloc[:, 1]).sum()
    if sum_gt_abs == 0:
        return np.nan
    return 1 - (total_abs_diff / (2 * sum_gt_abs))


def estimation_accuracy_per_meter(predictions, ground_truth):
    """Compute the estimation accuracy (device level) for each appliance.

    This variant of the estimation accuracy metric measures the
    disaggregation accuracy on a per‑appliance basis【459102480518500†L2351-L2359】.  It is
    defined as:

    .. math::
        EACC^{(n)} = 1 - \frac{\sum_{t=1}^T |y_t^{(n)} - \hat{y}_t^{(n)}|}{2 \sum_{t=1}^T |y_t^{(n)}|}

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup

    Returns
    -------
    pd.Series
        A Series indexed by meter instance where each value is the
        estimation accuracy for that appliance.  If an appliance has
        zero ground truth energy the corresponding entry is NaN.
    """
    eacc = {}
    both_sets_of_meters = iterate_through_submeters_of_two_metergroups(
        predictions, ground_truth
    )
    for pred_meter, ground_truth_meter in both_sets_of_meters:
        total_abs_diff = 0.0
        sum_gt_abs = 0.0
        for aligned_meters_chunk in align_two_meters(pred_meter, ground_truth_meter):
            diff = aligned_meters_chunk.iloc[:, 0] - aligned_meters_chunk.iloc[:, 1]
            diff.dropna(inplace=True)
            total_abs_diff += abs(diff).sum()
            sum_gt_abs += abs(aligned_meters_chunk.iloc[:, 1]).sum()
        if sum_gt_abs == 0:
            eacc_value = np.nan
        else:
            eacc_value = 1 - (total_abs_diff / (2 * sum_gt_abs))
        eacc[pred_meter.instance()] = eacc_value
    return pd.Series(eacc)


def user_defined_metric(
    predictions,
    ground_truth,
    func: Callable[[pd.Series, pd.Series], float],
    align_on: str = "power",
    per_meter: bool = True,
    concat_chunks: bool = True,
    **kwargs,
):
    """
    Apply a user-supplied metric to aligned prediction & ground-truth data.

    Parameters
    ----------
    predictions, ground_truth : nilmtk.MeterGroup
        As in the other metrics: both should contain the *same* set of submeters.
    func : callable
        A function with signature `func(y_pred: pd.Series, y_true: pd.Series, **kwargs) -> float`
        returning a single scalar for the inputs provided. It will be called either:
          * once per meter (per_meter=True), or
          * once over all meters concatenated together (per_meter=False).
        The Series passed in are *time-aligned* and have NaNs dropped.
    align_on : {"power", "when_on"}, default "power"
        Alignment mode: use raw power ("power", the default) or on/off states ("when_on"),
        mirroring how other NILMTK metrics call `align_two_meters`.
    per_meter : bool, default True
        If True, returns a `pd.Series` with one scalar per meter instance.
        If False, concatenates *all* meters' aligned data and returns a single float.
    concat_chunks : bool, default True
        If True, concatenates all aligned chunks for a meter before calling `func`.
        If False, calls `func` on each chunk and returns a length-weighted average.
    **kwargs :
        Extra keyword arguments forwarded to `func`.

    Returns
    -------
    pd.Series or float
        Per-meter Series (per_meter=True) or a single float (per_meter=False).

    Notes
    -----
    * If no aligned samples exist for a meter (or overall), returns NaN for that entry.
    * This keeps the same alignment & iteration strategy used in built-in metrics.
    """
    # choose alignment mode
    align_kind = None if align_on == "power" else "when_on"

    # per-meter computation
    if per_meter:
        results = {}
        both_sets = iterate_through_submeters_of_two_metergroups(
            predictions, ground_truth
        )
        for pred_meter, gt_meter in both_sets:
            preds_list, gts_list, lens_list = [], [], []
            for aligned_chunk in align_two_meters(pred_meter, gt_meter, align_kind):
                # columns: [pred, gt] in that order
                chunk = aligned_chunk.iloc[:, [0, 1]].dropna()
                if len(chunk) == 0:
                    continue
                preds_list.append(chunk.iloc[:, 0])
                gts_list.append(chunk.iloc[:, 1])
                lens_list.append(len(chunk))

            if not preds_list:
                results[pred_meter.instance()] = np.nan
                continue

            if concat_chunks:
                y_pred = pd.concat(preds_list)
                y_true = pd.concat(gts_list)
                try:
                    results[pred_meter.instance()] = func(y_pred, y_true, **kwargs)
                except Exception as e:
                    warn(
                        f"user_defined_metric(func=...) raised {e} for meter {pred_meter}."
                    )
                    results[pred_meter.instance()] = np.nan
            else:
                # length-weighted average of chunk-level scores
                scores = []
                for p, g, L in zip(preds_list, gts_list, lens_list):
                    try:
                        s = func(p, g, **kwargs)
                        scores.append((s, L))
                    except Exception as e:
                        warn(
                            f"user_defined_metric(func=...) raised {e} on a chunk for meter {pred_meter}."
                        )
                if not scores:
                    results[pred_meter.instance()] = np.nan
                else:
                    total_L = sum(L for _, L in scores)
                    results[pred_meter.instance()] = (
                        sum(s * L for s, L in scores) / total_L
                    )

        return pd.Series(results)

    # aggregate across all meters (single scalar)
    else:
        preds_all, gts_all = [], []
        both_sets = iterate_through_submeters_of_two_metergroups(
            predictions, ground_truth
        )
        for pred_meter, gt_meter in both_sets:
            for aligned_chunk in align_two_meters(pred_meter, gt_meter, align_kind):
                chunk = aligned_chunk.iloc[:, [0, 1]].dropna()
                if len(chunk) == 0:
                    continue
                preds_all.append(chunk.iloc[:, 0])
                gts_all.append(chunk.iloc[:, 1])

        if not preds_all:
            return np.nan

        y_pred = pd.concat(preds_all) if concat_chunks else preds_all
        y_true = pd.concat(gts_all) if concat_chunks else gts_all

        # In aggregate mode we still expect `func` to accept Series; if the user
        # wants to handle lists of chunks, they can pass concat_chunks=False and
        # write `func` to accept lists (documented here for flexibility).
        try:
            if concat_chunks:
                return func(y_pred, y_true, **kwargs)
            else:
                # If concat_chunks=False, try to reduce by length-weighted averaging
                # using the user function per chunk.
                scores, lens = [], []
                for p, g in zip(y_pred, y_true):  # lists of Series
                    s = func(p, g, **kwargs)
                    scores.append(s)
                    lens.append(len(p))
                return (
                    (np.dot(scores, lens) / np.sum(lens))
                    if np.sum(lens) > 0
                    else np.nan
                )
        except Exception as e:
            warn(f"user_defined_metric(func=...) raised {e} in aggregate mode.")
            return np.nan


##### FUNCTIONS BELOW THIS LINE HAVE NOT YET BEEN CONVERTED TO NILMTK v0.2 #####


"""
def confusion_matrices(predicted_states, ground_truth_states):
    '''Compute confusion matrix between appliance states for each appliance

    Parameters
    ----------

    predicted_state: Pandas DataFrame of type {appliance :
         [array of predicted states]}

    ground_truth_state: Pandas DataFrame of type {appliance :
        [array of ground truth states]}

    Returns
    -------
    dict of type {appliance : confusion matrix}
    '''

    re = {}

    for appliance in predicted_states:
        matrix = np.zeros([np.max(ground_truth_states[appliance]) + 1,
                           np.max(ground_truth_states[appliance]) + 1])
        for time in predicted_states[appliance]:
            matrix[predicted_states.values[time, appliance],
                   ground_truth_states.values[time, appliance]] += 1
        re[appliance] = matrix

    return re


def tp_fp_fn_tn(predicted_states, ground_truth_states):
    '''Compute counts of True Positives, False Positives, False Negatives, True Negatives
    
    .. math::
        TP^{(n)} = 
        \\sum_{t}
        and \\left ( x^{(n)}_t = on, \\hat{x}^{(n)}_t = on \\right )
        
        FP^{(n)} = 
        \\sum_{t}
        and \\left ( x^{(n)}_t = off, \\hat{x}^{(n)}_t = on \\right )
        
        FN^{(n)} = 
        \\sum_{t}
        and \\left ( x^{(n)}_t = on, \\hat{x}^{(n)}_t = off \\right )
        
        TN^{(n)} = 
        \\sum_{t}
        and \\left ( x^{(n)}_t = off, \\hat{x}^{(n)}_t = off \\right )

    Parameters
    ----------

    predicted_state: Pandas DataFrame of type {appliance :
         [array of predicted states]}

    ground_truth_state: Pandas DataFrame of type {appliance :
        [array of ground truth states]}

    Returns
    -------
    numpy array where columns represent appliances and rows represent: [TP, FP, FN, TN]
    '''

    # assumes state 0 = off, all other states = on
    predicted_states_on = predicted_states > 0
    ground_truth_states_on = ground_truth_states > 0

    tp = np.sum(np.logical_and(predicted_states_on.values == True,
                ground_truth_states_on.values == True), axis=0)
    fp = np.sum(np.logical_and(predicted_states_on.values == True,
                ground_truth_states_on.values == False), axis=0)
    fn = np.sum(np.logical_and(predicted_states_on.values == False,
                ground_truth_states_on.values == True), axis=0)
    tn = np.sum(np.logical_and(predicted_states_on.values == False,
                ground_truth_states_on.values == False), axis=0)

    return np.array([tp, fp, fn, tn]).astype(float)


def tpr_fpr(predicted_states, ground_truth_states):
    '''Compute True Positive Rate and False Negative Rate
    
    .. math::
        TPR^{(n)} = \\frac{TP}{\\left ( TP + FN \\right )}
        
        FPR^{(n)} = \\frac{FP}{\\left ( FP + TN \\right )}

    Parameters
    ----------

    predicted_state: Pandas DataFrame of type {appliance :
         [array of predicted states]}

    ground_truth_state: Pandas DataFrame of type {appliance :
        [array of ground truth states]}

    Returns
    -------
    numpy array where columns represent appliances and rows represent: [TPR, FPR]
    '''

    tfpn = tp_fp_fn_tn(predicted_states, ground_truth_states)

    tpr = tfpn[0, :] / (tfpn[0, :] + tfpn[2, :])
    fpr = tfpn[1, :] / (tfpn[1, :] + tfpn[3, :])

    return np.array([tpr, fpr])


def precision_recall(predicted_states, ground_truth_states):
    '''Compute Precision and Recall
    
    .. math::
        Precision^{(n)} = \\frac{TP}{\\left ( TP + FP \\right )}
        
        Recall^{(n)} = \\frac{TP}{\\left ( TP + FN \\right )}

    Parameters
    ----------

    predicted_state: Pandas DataFrame of type {appliance :
         [array of predicted states]}

    ground_truth_state: Pandas DataFrame of type {appliance :
        [array of ground truth states]}

    Returns
    -------
    numpy array where columns represent appliances and rows represent: [Precision, Recall]
    '''

    tfpn = tp_fp_fn_tn(predicted_states, ground_truth_states)

    prec = tfpn[0, :] / (tfpn[0, :] + tfpn[1, :])
    rec = tfpn[0, :] / (tfpn[0, :] + tfpn[2, :])

    return np.array([prec, rec])


def hamming_loss(predicted_state, ground_truth_state):
    '''Compute Hamming loss
    
    .. math::
        HammingLoss = 
        \\frac{1}{T} \\sum_{t}
        \\frac{1}{N} \\sum_{n}
        xor \\left ( x^{(n)}_t, \\hat{x}^{(n)}_t \\right )

    Parameters
    ----------

    predicted_state: Pandas DataFrame of type {appliance :
         [array of predicted states]}

    ground_truth_state: Pandas DataFrame of type {appliance :
        [array of ground truth states]}

    Returns
    -------
    float of hamming_loss
    '''

    num_appliances = np.size(ground_truth_state.values, axis=1)

    xors = np.sum((predicted_state.values != ground_truth_state.values),
                  axis=1) / num_appliances

    return np.mean(xors)
"""
