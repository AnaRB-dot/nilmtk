import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import clear_output

from nilmtk.dataset import DataSet
from nilmtk.losses import *
from nilmtk.metergroup import MeterGroup


class API:
    """
    The API ia designed for rapid experimentation with NILM Algorithms.
    """

    def __init__(self, params):
        """
        Initialize the API with default parameters and then start the experiment.
        """

        self.appliances = []
        self.train_submeters = []
        self.train_mains = pd.DataFrame()
        self.test_submeters = []
        self.test_mains = pd.DataFrame()
        self.gt_overall = {}
        self.pred_overall = {}
        self.classifiers = []
        self.errors = []
        self.errors_keys = []
        self.power = params["power"]
        for elems in params["appliances"]:
            self.appliances.append(elems)
        # Modification for validation
        self.val_mains = []
        self.val_submeters = []
        self.metrics = params.get("test", {}).get("metrics", [])
        self.val_metrics = params.get("val_metrics", self.metrics)
        # temporal split control (off by default to avoid breaking old configs)
        split_cfg = params.get("temporal_split", {})
        self.enable_temporal_split = split_cfg.get("enabled", False)
        ratios = split_cfg.get("ratios", {"train": 0.7, "val": 0.2, "test": 0.1})
        self.split_train = float(ratios.get("train", 0.7))
        self.split_val = float(ratios.get("val", 0.2))
        self.split_test = float(ratios.get("test", 0.1))
        assert (
            abs(self.split_train + self.split_val + self.split_test - 1.0) < 1e-6
        ), "temporal_split.ratios must sum to 1.0"

        self.train_datasets_dict = params["train"]["datasets"]
        self.test_datasets_dict = params["test"]["datasets"]
        self.metrics = params["test"]["metrics"]
        self.methods = params["methods"]
        self.sample_period = params.get("sample_rate", 1)
        self.artificial_aggregate = params.get("artificial_aggregate", False)
        self.chunk_size = params.get("chunk_size", None)
        self.display_predictions = params.get("display_predictions", False)
        self.DROP_ALL_NANS = params.get("DROP_ALL_NANS", True)
        self.site_only = params.get("site_only", False)
        self.experiment()

    def _temporal_split(self, mains_df, appliance_dfs):
        """Split mains_df and each appliance df by time (70/20/10 or as configured)."""
        n = len(mains_df)
        if n == 0:
            return (mains_df, []), (mains_df, []), (mains_df, [])

        # use integer positions to avoid issues with irregular timestamps
        idx_train_end = int(n * self.split_train)
        idx_val_end = idx_train_end + int(n * self.split_val)

        mains_train = mains_df.iloc[:idx_train_end]
        mains_val = mains_df.iloc[idx_train_end:idx_val_end]
        mains_test = mains_df.iloc[idx_val_end:]

        apps_train = [a.iloc[:idx_train_end] for a in appliance_dfs]
        apps_val = [a.iloc[idx_train_end:idx_val_end] for a in appliance_dfs]
        apps_test = [a.iloc[idx_val_end:] for a in appliance_dfs]

        return (mains_train, apps_train), (mains_val, apps_val), (mains_test, apps_test)

        # --- NEW: split helpers ----------------------------------------------------

    def experiment(self):
        """
        Calls the Experiments with the specified parameters
        """

        self.store_classifier_instances()
        d = self.train_datasets_dict

        # --- NEW: prepare temporal splits once (from the TRAIN datasets) ---
        if self.enable_temporal_split:
            print(
                "Temporal split ON (train/val/test = "
                f"{int(self.split_train*100)}/{int(self.split_val*100)}/{int(self.split_test*100)})"
            )
            self.prepare_splits_jointly(d)

        for model_name, clf in self.classifiers:
            print("Started training for ", clf.MODEL_NAME)

            # If a pretrained path is set, skip training
            if hasattr(clf, "load_model_path") and clf.load_model_path:
                print(clf.MODEL_NAME, " is loading the pretrained model")
                continue

            # --- TRAIN ---
            if self.chunk_size and not self.enable_temporal_split:
                # keep existing chunk-wise behavior only when split is OFF
                if clf.chunk_wise_training:
                    if hasattr(clf, "n_epochs"):
                        n_epochs = clf.n_epochs
                        clf.n_epochs = 1
                    else:
                        n_epochs = 1
                    print("Chunk wise training for ", clf.MODEL_NAME)
                    for i in range(n_epochs):
                        self.train_chunk_wise(clf, d, i)
                else:
                    print("Joint training for ", clf.MODEL_NAME)
                    self.train_jointly(clf, d)
            else:
                # Joint training; when split is ON we use the prepared 70% buffer
                print("Joint training for ", clf.MODEL_NAME)
                if self.enable_temporal_split:
                    clf.partial_fit(self.train_mains, self.train_submeters)
                else:
                    self.train_jointly(clf, d)

            print("Finished training for ", clf.MODEL_NAME)
            clear_output()

        # --- EVALUATION ---
        if self.enable_temporal_split:
            print("Joint Validation for all algorithms")
            self.val_jointly()
            print("Joint Testing (temporal split) for all algorithms")
            self.test_jointly_from_memory()
        else:
            d = self.test_datasets_dict
            if self.chunk_size:
                print("Chunk Wise Testing for all algorithms")
                self.test_chunk_wise(d)
            else:
                print("Joint Testing for all algorithms")
                self.test_jointly(d)
        # --- NEW: split helpers ----------------------------------------------------

    def _temporal_split(self, mains_df, appliance_dfs):
        """Temporal split by row index using configured ratios."""
        n = len(mains_df)
        if n == 0:
            return (mains_df, []), (mains_df, []), (mains_df, [])
        i_tr = int(n * self.split_train)
        i_va = i_tr + int(n * self.split_val)

        m_tr = mains_df.iloc[:i_tr]
        m_va = mains_df.iloc[i_tr:i_va]
        m_te = mains_df.iloc[i_va:]

        a_tr = [a.iloc[:i_tr] for a in appliance_dfs]
        a_va = [a.iloc[i_tr:i_va] for a in appliance_dfs]
        a_te = [a.iloc[i_va:] for a in appliance_dfs]
        return (m_tr, a_tr), (m_va, a_va), (m_te, a_te)

    def prepare_splits_jointly(self, d):
        """Load from d (train datasets) once and build train/val/test buffers."""
        print(
            "............... Loading Data and building temporal splits ..................."
        )
        self.train_mains, self.val_mains, self.test_mains = [], [], []
        n_apps = len(self.appliances)
        tr_apps = [[] for _ in range(n_apps)]
        va_apps = [[] for _ in range(n_apps)]
        te_apps = [[] for _ in range(n_apps)]

        for dataset in d:
            print("Loading data for ", dataset, " dataset")
            ds = DataSet(d[dataset]["path"])
            for building in d[dataset]["buildings"]:
                print("Loading building ... ", building)
                ds.set_window(
                    start=d[dataset]["buildings"][building]["start_time"],
                    end=d[dataset]["buildings"][building]["end_time"],
                )

                mains = next(
                    ds.buildings[building]
                    .elec.mains()
                    .load(
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                )
                mains = mains[[list(mains.columns)[0]]]

                apps = []
                for appliance_name in self.appliances:
                    a = next(
                        ds.buildings[building]
                        .elec[appliance_name]
                        .load(
                            physical_quantity="power",
                            ac_type=self.power["appliance"],
                            sample_period=self.sample_period,
                        )
                    )
                    a = a[[list(a.columns)[0]]]
                    apps.append(a)

                if self.DROP_ALL_NANS:
                    mains, apps = self.dropna(mains, apps)

                if self.artificial_aggregate:
                    print("Creating an Artificial Aggregate")
                    mains = pd.DataFrame(
                        np.zeros(apps[0].shape),
                        index=apps[0].index,
                        columns=apps[0].columns,
                    )
                    for ar in apps:
                        mains += ar

                (m_tr, a_tr), (m_va, a_va), (m_te, a_te) = self._temporal_split(
                    mains, apps
                )

                self.train_mains.append(m_tr)
                self.val_mains.append(m_va)
                self.test_mains.append(m_te)

                for i in range(n_apps):
                    tr_apps[i].append(a_tr[i])
                    va_apps[i].append(a_va[i])
                    te_apps[i].append(a_te[i])

        self.train_submeters = [
            (name, tr_apps[i]) for i, name in enumerate(self.appliances)
        ]
        self.val_submeters = [
            (name, va_apps[i]) for i, name in enumerate(self.appliances)
        ]
        self.test_submeters = [
            (name, te_apps[i]) for i, name in enumerate(self.appliances)
        ]

    def _pack_split_as_test(self, mains_list, app_pairs):
        """Pack a split into self.test_* the way call_predict expects."""
        if len(mains_list) > 1:
            packed_mains = [pd.concat(mains_list)]
        else:
            packed_mains = [mains_list[0]]
        packed_subs = []
        for app_name, app_list in app_pairs:
            packed_subs.append(
                (app_name, [pd.concat(app_list)] if len(app_list) > 1 else app_list)
            )
        self.test_mains = packed_mains
        self.test_submeters = packed_subs

    def val_jointly(self):
        """Evaluate on the validation split."""
        self._pack_split_as_test(self.val_mains, self.val_submeters)
        self.storing_key = "VAL"
        self.call_predict(self.classifiers, timezone="UTC")

    def test_jointly_from_memory(self):
        """Evaluate on the held‑out test split from temporal splitting."""
        self._pack_split_as_test(self.test_mains, self.test_submeters)
        self.storing_key = "TEST_SPLIT"
        self.call_predict(self.classifiers, timezone="UTC")

    def train_chunk_wise(self, clf, d, current_epoch):
        """
        This function loads the data from buildings and datasets with the specified chunk size and trains on each of them.
        """

        for dataset in d:
            # Loading the dataset
            print("Loading data for ", dataset, " dataset")
            for building in d[dataset]["buildings"]:
                # Loading the building
                train = DataSet(d[dataset]["path"])
                print("Loading building ... ", building)
                train.set_window(
                    start=d[dataset]["buildings"][building]["start_time"],
                    end=d[dataset]["buildings"][building]["end_time"],
                )
                mains_iterator = (
                    train.buildings[building]
                    .elec.mains()
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                )
                appliance_iterators = [
                    train.buildings[building]
                    .elec[app_name]
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["appliance"],
                        sample_period=self.sample_period,
                    )
                    for app_name in self.appliances
                ]
                print(train.buildings[building].elec.mains())
                for chunk_num, chunk in enumerate(
                    train.buildings[building]
                    .elec.mains()
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                ):
                    # Loading the chunk for the specifeid building
                    # Dummry loop for executing on outer level. Just for looping till end of a chunk
                    print("Starting enumeration..........")
                    train_df = next(mains_iterator)
                    appliance_readings = []
                    for i in appliance_iterators:
                        try:
                            appliance_df = next(i)
                        except StopIteration:
                            appliance_df = pd.DataFrame()
                        appliance_readings.append(appliance_df)

                    if self.DROP_ALL_NANS:
                        train_df, appliance_readings = self.dropna(
                            train_df, appliance_readings
                        )

                    if self.artificial_aggregate:
                        print("Creating an Artificial Aggregate")
                        train_df = pd.DataFrame(
                            np.zeros(appliance_readings[0].shape),
                            index=appliance_readings[0].index,
                            columns=appliance_readings[0].columns,
                        )
                        for app_reading in appliance_readings:
                            train_df += app_reading
                    train_appliances = []

                    for cnt, i in enumerate(appliance_readings):
                        train_appliances.append((self.appliances[cnt], [i]))

                    self.train_mains = [train_df]
                    self.train_submeters = train_appliances
                    clf.partial_fit(
                        self.train_mains, self.train_submeters, current_epoch
                    )

        print("...............Finished the Training Process ...................")

    def test_chunk_wise(self, d):

        print("...............Started  the Testing Process ...................")

        for dataset in d:
            print("Loading data for ", dataset, " dataset")
            for building in d[dataset]["buildings"]:
                test = DataSet(d[dataset]["path"])
                test.set_window(
                    start=d[dataset]["buildings"][building]["start_time"],
                    end=d[dataset]["buildings"][building]["end_time"],
                )
                mains_iterator = (
                    test.buildings[building]
                    .elec.mains()
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                )
                appliance_iterators = [
                    test.buildings[building]
                    .elec[app_name]
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["appliance"],
                        sample_period=self.sample_period,
                    )
                    for app_name in self.appliances
                ]
                for chunk_num, chunk in enumerate(
                    test.buildings[building]
                    .elec.mains()
                    .load(
                        chunksize=self.chunk_size,
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                ):
                    test_df = next(mains_iterator)
                    appliance_readings = []
                    for i in appliance_iterators:
                        try:
                            appliance_df = next(i)
                        except StopIteration:
                            appliance_df = pd.DataFrame()

                        appliance_readings.append(appliance_df)

                    if self.DROP_ALL_NANS:
                        test_df, appliance_readings = self.dropna(
                            test_df, appliance_readings
                        )

                    if self.artificial_aggregate:
                        print("Creating an Artificial Aggregate")
                        test_df = pd.DataFrame(
                            np.zeros(appliance_readings[0].shape),
                            index=appliance_readings[0].index,
                            columns=appliance_readings[0].columns,
                        )
                        for app_reading in appliance_readings:
                            test_df += app_reading

                    test_appliances = []

                    for cnt, i in enumerate(appliance_readings):
                        test_appliances.append((self.appliances[cnt], [i]))

                    self.test_mains = [test_df]
                    self.test_submeters = test_appliances
                    print(
                        "Results for Dataset {dataset} Building {building} Chunk {chunk_num}".format(
                            dataset=dataset, building=building, chunk_num=chunk_num
                        )
                    )
                    self.storing_key = (
                        str(dataset) + "_" + str(building) + "_" + str(chunk_num)
                    )
                    self.call_predict(self.classifiers, test.metadata["timezone"])

    def train_jointly(self, clf, d):

        # This function has a few issues, which should be addressed soon
        print("............... Loading Data for training ...................")
        # store the train_main readings for all buildings
        self.train_mains = []
        self.train_submeters = [[] for i in range(len(self.appliances))]
        for dataset in d:
            print("Loading data for ", dataset, " dataset")
            train = DataSet(d[dataset]["path"])
            for building in d[dataset]["buildings"]:
                print("Loading building ... ", building)
                train.set_window(
                    start=d[dataset]["buildings"][building]["start_time"],
                    end=d[dataset]["buildings"][building]["end_time"],
                )
                train_df = next(
                    train.buildings[building]
                    .elec.mains()
                    .load(
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                )
                train_df = train_df[[list(train_df.columns)[0]]]
                appliance_readings = []

                for appliance_name in self.appliances:
                    appliance_df = next(
                        train.buildings[building]
                        .elec[appliance_name]
                        .load(
                            physical_quantity="power",
                            ac_type=self.power["appliance"],
                            sample_period=self.sample_period,
                        )
                    )
                    appliance_df = appliance_df[[list(appliance_df.columns)[0]]]
                    appliance_readings.append(appliance_df)

                if self.DROP_ALL_NANS:
                    train_df, appliance_readings = self.dropna(
                        train_df, appliance_readings
                    )

                if self.artificial_aggregate:
                    print("Creating an Artificial Aggregate")
                    train_df = pd.DataFrame(
                        np.zeros(appliance_readings[0].shape),
                        index=appliance_readings[0].index,
                        columns=appliance_readings[0].columns,
                    )
                    for app_reading in appliance_readings:
                        train_df += app_reading

                self.train_mains.append(train_df)
                for i, appliance_name in enumerate(self.appliances):
                    self.train_submeters[i].append(appliance_readings[i])

        appliance_readings = []
        for i, appliance_name in enumerate(self.appliances):
            appliance_readings.append((appliance_name, self.train_submeters[i]))

        self.train_submeters = appliance_readings

        clf.partial_fit(self.train_mains, self.train_submeters)

    def test_jointly(self, d):
        # store the test_main readings for all buildings
        for dataset in d:
            print("Loading data for ", dataset, " dataset")
            test = DataSet(d[dataset]["path"])
            for building in d[dataset]["buildings"]:
                test.set_window(
                    start=d[dataset]["buildings"][building]["start_time"],
                    end=d[dataset]["buildings"][building]["end_time"],
                )
                test_mains = next(
                    test.buildings[building]
                    .elec.mains()
                    .load(
                        physical_quantity="power",
                        ac_type=self.power["mains"],
                        sample_period=self.sample_period,
                    )
                )
                if self.DROP_ALL_NANS and self.site_only:
                    test_mains, _ = self.dropna(test_mains, [])

                if self.site_only is not True:
                    appliance_readings = []

                    for appliance in self.appliances:
                        test_df = next(
                            (
                                test.buildings[building]
                                .elec[appliance]
                                .load(
                                    physical_quantity="power",
                                    ac_type=self.power["appliance"],
                                    sample_period=self.sample_period,
                                )
                            )
                        )
                        appliance_readings.append(test_df)

                    if self.DROP_ALL_NANS:
                        test_mains, appliance_readings = self.dropna(
                            test_mains, appliance_readings
                        )

                    if self.artificial_aggregate:
                        print("Creating an Artificial Aggregate")
                        test_mains = pd.DataFrame(
                            np.zeros(appliance_readings[0].shape),
                            index=appliance_readings[0].index,
                            columns=appliance_readings[0].columns,
                        )
                        for app_reading in appliance_readings:
                            test_mains += app_reading
                    for i, appliance_name in enumerate(self.appliances):
                        self.test_submeters.append(
                            (appliance_name, [appliance_readings[i]])
                        )

                self.test_mains = [test_mains]
                self.storing_key = str(dataset) + "_" + str(building)
                self.call_predict(self.classifiers, test.metadata["timezone"])

    def dropna(self, mains_df, appliance_dfs=[]):
        """
        Drops the missing values in the Mains reading and appliance readings and returns consistent data by copmuting the intersection
        """
        print("Dropping missing values")

        # The below steps are for making sure that data is consistent by doing intersection across appliances
        mains_df = mains_df.dropna()
        ix = mains_df.index
        mains_df = mains_df.loc[ix]
        for i in range(len(appliance_dfs)):
            appliance_dfs[i] = appliance_dfs[i].dropna()

        for app_df in appliance_dfs:
            ix = ix.intersection(app_df.index)
        mains_df = mains_df.loc[ix]
        new_appliances_list = []
        for app_df in appliance_dfs:
            new_appliances_list.append(app_df.loc[ix])
        return mains_df, new_appliances_list

    def store_classifier_instances(self):
        """
        This function is reponsible for initializing the models with the specified model parameters
        """
        for name in self.methods:
            try:

                clf = self.methods[name]
                self.classifiers.append((name, clf))

            except Exception as e:
                print(
                    "\n\nThe method {model_name} specied does not exist. \n\n".format(
                        model_name=name
                    )
                )
                print(e)

    def call_predict(self, classifiers, timezone):
        """
        This functions computers the predictions on the self.test_mains using all the trained models and then compares different learn't models using the metrics specified
        """

        pred_overall = {}
        gt_overall = {}
        for name, clf in classifiers:
            gt_overall, pred_overall[name] = self.predict(
                clf, self.test_mains, self.test_submeters, self.sample_period, timezone
            )

        self.gt_overall = gt_overall
        self.pred_overall = pred_overall
        if self.site_only is not True:
            if gt_overall.size == 0:
                print("No samples found in ground truth")
                return None
            for metric in self.metrics:
                try:
                    loss_function = globals()[metric]
                except:
                    print("Loss function ", metric, " is not supported currently!")
                    continue

                computed_metric = {}
                for clf_name, clf in classifiers:
                    computed_metric[clf_name] = self.compute_loss(
                        gt_overall, pred_overall[clf_name], loss_function
                    )
                computed_metric = pd.DataFrame(computed_metric)
                print("............ ", metric, " ..............")
                print(computed_metric)
                self.errors.append(computed_metric)
                self.errors_keys.append(self.storing_key + "_" + metric)

        if self.display_predictions:
            if self.site_only != True:
                for i in gt_overall.columns:
                    plt.figure()
                    # plt.plot(self.test_mains[0],label='Mains reading')
                    plt.plot(gt_overall[i], label="Truth")
                    for clf in pred_overall:
                        plt.plot(pred_overall[clf][i], label=clf)
                        plt.xticks(rotation=90)
                    plt.title(i)
                    plt.legend()
                    plt.xlabel("Time")
                    plt.ylabel("Power (W)")
                plt.show()

    def predict(self, clf, test_elec, test_submeters, sample_period, timezone):
        print("Generating predictions for :", clf.MODEL_NAME)
        """
        Generates predictions on the test dataset using the specified classifier.
        """

        # "ac_type" varies according to the dataset used.
        # Make sure to use the correct ac_type before using the default parameters in this code.

        pred_list = clf.disaggregate_chunk(test_elec)

        # It might not have time stamps sometimes due to neural nets
        # It has the readings for all the appliances

        concat_pred_df = pd.concat(pred_list, axis=0)

        gt = {}
        for meter, data in test_submeters:
            concatenated_df_app = pd.concat(data, axis=1)
            index = concatenated_df_app.index
            gt[meter] = pd.Series(concatenated_df_app.values.flatten(), index=index)

        gt_overall = pd.DataFrame(gt, dtype="float32")
        pred = {}

        if self.site_only is True:
            for app_name in concat_pred_df.columns:
                app_series_values = concat_pred_df[app_name].values.flatten()
                pred[app_name] = pd.Series(app_series_values)
            pred_overall = pd.DataFrame(pred, dtype="float32")
            pred_overall.plot(label="Pred")
            plt.title("Disaggregated Data")
            plt.legend()

        else:
            for app_name in concat_pred_df.columns:
                app_series_values = concat_pred_df[app_name].values.flatten()
                # Neural nets do extra padding sometimes, to fit, so get rid of extra predictions
                app_series_values = app_series_values[: len(gt_overall[app_name])]
                pred[app_name] = pd.Series(app_series_values, index=gt_overall.index)
            pred_overall = pd.DataFrame(pred, dtype="float32")

        return gt_overall, pred_overall

    # metrics
    def compute_loss(self, gt, clf_pred, loss_function):
        error = {}
        for app_name in gt.columns:
            error[app_name] = loss_function(gt[app_name], clf_pred[app_name])
        return pd.Series(error)
