#https://www.tensorflow.org/tutorials/structured_data/time_series#1_indexes_and_offsets
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt


class MultiSensorWindowGenerator:
  """
    The Window Generator creates datasets of windows of data for training machine learning models for prediction.
    The windows are created from all sensors, but no data is overlapped from sensors.
  """

  def __init__(self, input_width, label_width, shift,
               train_dict, val_dict, test_dict,
               label_columns=None, batch_size=32):
    """
    The __init__ method computes the indexes and offsets needed for window creation.

    https://www.tensorflow.org/tutorials/structured_data/time_series#1_indexes_and_offsets
    """

    # Store the raw dicts of dataframes: {sensor_id: df}
    self.train_dict = train_dict
    self.val_dict = val_dict
    self.test_dict = test_dict
    self.batch_size = batch_size

    # Take any one dataframe as an example to get column names
    ex_df_cols = next(iter(train_dict.values()))

    # Work out the label column indices.
    self.label_columns = label_columns
    if label_columns is not None:
      self.label_columns_indices = {
          name: i for i, name in enumerate(label_columns)
      }
    self.column_indices = {
        name: i for i, name in enumerate(ex_df_cols.columns)
    }

    # Window parameters (same as tutorial)
    self.input_width = input_width
    self.label_width = label_width
    self.shift = shift

    self.total_window_size = input_width + shift

    self.input_slice = slice(0, input_width)
    self.input_indices = np.arange(self.total_window_size)[self.input_slice]

    self.label_start = self.total_window_size - self.label_width
    self.labels_slice = slice(self.label_start, None)
    self.label_indices = np.arange(self.total_window_size)[self.labels_slice]


  def split_window(self, features):
    """
    The split_window method splits the data into the actual window with the precomputed indexes and offsets of the __init__ method.

    https://www.tensorflow.org/tutorials/structured_data/time_series#2_split
    """
    inputs = features[:, self.input_slice, :]
    labels = features[:, self.labels_slice, :]
    if self.label_columns is not None:
      labels = tf.stack(
          [labels[:, :, self.column_indices[name]] for name in self.label_columns],
          axis=-1)

    # Slicing doesn't preserve static shape information, so set the shapes
    # manually. This way the `tf.data.Datasets` are easier to inspect.
    inputs.set_shape([None, self.input_width, None])
    labels.set_shape([None, self.label_width, None])

    return inputs, labels


  def _make_dataset_for_df(self, df):
    """
    Helper for each sensors dataframe

    :param df:
    :return:
    """
    data = np.array(df, dtype=np.float32)

    ds = tf.keras.utils.timeseries_dataset_from_array(
      data=data,
      targets=None,
      sequence_length=self.total_window_size,
      sequence_stride=1,
      shuffle=True,
      batch_size=self.batch_size,
    )
    ds = ds.map(self.split_window)
    return ds


  def make_dataset(self, data_dict):
    """
    TODO describe method

    https://www.tensorflow.org/tutorials/structured_data/time_series#4_create_tfdatadatasets

    :param data_dict:
    :return:
    """

    # data_dict: {sensor_id: df}
    ds_list = []
    for sensor_id, df in data_dict.items():
      ds_sensor = self._make_dataset_for_df(df)
      ds_list.append(ds_sensor)

    # Concatenate: windows from all sensors into one big dataset
    ds = ds_list[0]
    for other in ds_list[1:]:
      ds = ds.concatenate(other)

    return ds

  @property
  def train(self):
    """
    Training dataset
    """
    return self.make_dataset(self.train_dict)

  @property
  def val(self):
    """
    Validation dataset
    """
    return self.make_dataset(self.val_dict)

  @property
  def test(self):
    """
    Test dataset
    """
    return self.make_dataset(self.test_dict)

  @property
  def example(self):
    """
    Example dataset, get one batch of examples for plotting etc.
    """
    result = getattr(self, '_example', None)
    if result is None:
      result = next(iter(self.train))
      self._example = result
    return result

  @example.setter
  def example(self, value):
      """
      Allows manually setting the example batch.
      """
      self._example = value


  def __repr__(self):
    return '\n'.join([
        f'Total window size: {self.total_window_size}',
        f'Input indices: {self.input_indices}',
        f'Label indices: {self.label_indices}',
        f'Label column name(s): {self.label_columns}',
    ])


  def plot(self, model=None, plot_col=None, max_subplots=3):
    """
    Visualize split windows in subplots.

    https://www.tensorflow.org/tutorials/structured_data/time_series#3_plot

    :param model:
    :param plot_col:
    :param max_subplots:
    :return:
    """
    # If no feature is provided, use the first feature available
    if plot_col is None:
      plot_col = list(self.column_indices.keys())[0]

    inputs, labels = self.example
    plt.figure(figsize=(12, 8))
    plot_col_index = self.column_indices[plot_col]
    max_n = min(max_subplots, len(inputs))
    for n in range(max_n):
      plt.subplot(max_n, 1, n + 1)
      plt.ylabel(f'{plot_col} [normed]')
      plt.plot(self.input_indices, inputs[n, :, plot_col_index],
               label='Inputs', marker='.', zorder=-10)

      if self.label_columns:
          label_col_index = self.label_columns_indices.get(plot_col, None)
      else:
          label_col_index = plot_col_index

      if label_col_index is None:
          continue

      plt.scatter(self.label_indices, labels[n, :, label_col_index],
                  edgecolors='k', label='Labels', c='#2ca02c', s=64)
      if model is not None:
          predictions = model(inputs)
          plt.scatter(self.label_indices, predictions[n, :, label_col_index],
                      marker='X', edgecolors='k', label='Predictions',
                      c='#ff7f0e', s=64)

      if n == 0:
          plt.legend()

    plt.xlabel('Time [d]')


