import torch
import numpy as np
from collections import Counter
from torch.utils.data import Dataset
import pandas as pd
import sklearn.preprocessing

__all__ = ['StandardScaler', 'LabelEncoder', 'FreqLabelEncoder', 'DataFrameParser']


class StandardScaler(object):
    def __init__(self):
        self.loc = None
        self.scale = None

    def fit(self, x):
        self.normalizer = sklearn.preprocessing.QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(x.shape[0] // 30, 1000), 10),
            subsample=int(1e9),
            random_state=0,
        )        
        return self
    
    def transform(self, x):
        Quantized = self.normalizer.fit_transform(x.to_numpy().reshape(-1, 1))
        imputed = np.nan_to_num(Quantized)
        return imputed
    
    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def fit_invert(self, x, encoded_col):
        self.fit_transform(x)
        return self.normalizer.inverse_transform(encoded_col.to_numpy().reshape(-1,1))
    
class LabelEncoder(object):
    def __init__(self):
        self.mapping = dict()

    def __len__(self):
        return len(self.mapping)

    def fit(self, x):
        self.mapping = {v: i for i, v in enumerate(set(x))}
        return self

    def transform(self, x):
        return np.array(list(map(self.mapping.__getitem__, x)))
    
    def fit_bin_int(self, x):
        self.bin_int_encoder = x
        return self
    
    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def fit_int_transform(self, x):
        return np.array(x)
    
    def fit_invert(self, x, encoded_col):
        self.mapping = {v: i for i, v in enumerate(set(x))}
        inverse_mapping = {v: k for k, v in self.mapping.items()}
        return np.array(list(inverse_mapping[i] for i in encoded_col))
    
class FreqLabelEncoder(object):
    ''' A composition of label encoding and frequency encoding. Not reversible. '''
    def __init__(self):
        self.freq_counts = None

    def __len__(self):
        return len(self.lbl_encoder)

    def fit(self, x):
        self.freq_counts = Counter(x)
        self.lbl_encoder = LabelEncoder().fit(self.freq_counts.values())
        return self

    def transform(self, x):
        freq_encoded = np.array(list(map(self.freq_counts.__getitem__, x)))
        lbl_encoded = self.lbl_encoder.transform(freq_encoded)
        return lbl_encoded

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


class DataFrameParser(object):
    """ Transform dataframe to numpy array for modeling. Not a reversible process.
        It will reshuffle the columns according to datatype: binary->categorical->numerical
        Encoding:
            + Binary variables will be coded as 0, 1
            + Small categorical variables will be label encoded as integers.
            + Categorical variables with large cardinalities will go through count/frequency encoding before label encoding.
            + Numerical will be standardized.
        NaN handling:
            + Fill with mean for numerical. # TODO: Need handling of NaN in categorical? If present in training data is fine.
    """
    def __init__(self, max_cardinality=128):
        self.max_cardinality = max_cardinality
        self.binary_columns = list()
        self.categorical_columns = list() # variable name to mode mapping
        self._cards = list()
        self.numerical_columns = list()
        self.need_freq_encoding = set()
        self.need_int_encoding = list()
        self.need_bin_int = list()
        
    def fit(self, dataframe, threshold):
        
        self.new_dataframe = dataframe.copy()
        
        self._original_order = self.new_dataframe.columns.tolist()
        # dtype mapping retained for debugging but switch to pandas dtype checks on Series
        self._original_column_to_dtype = self.new_dataframe.dtypes.to_dict()

        # sort through columns in dataframe using pandas dtype introspection
        for column in list(self.new_dataframe.columns):
            s = self.new_dataframe[column]
            nunique = s.nunique(dropna=False)

            # Treat pandas categorical and object/string columns as categorical-like
            if pd.api.types.is_categorical_dtype(s) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                if nunique == 2:
                    self.binary_columns.append(column)
                else:
                    self.categorical_columns.append(column)
                    if nunique > self.max_cardinality:
                        self.need_freq_encoding.add(column)

            # Integer typed columns: binary/small-cardinality categorical vs numeric
            elif pd.api.types.is_integer_dtype(s):
                if nunique == 2:
                    self.binary_columns.append(column)
                    self.need_bin_int.append(column)
                elif 3 <= nunique <= 25:
                    self.categorical_columns.append(column)
                    self.need_int_encoding.append(column)
                else:
                    # Treat larger-cardinality integers as numerical
                    self.numerical_columns.append(column)
                    counts = s.value_counts()
                    repeated_entries = counts[counts > threshold * len(s)].index.tolist()

                    if len(repeated_entries) == 1:
                        new_column_name = 'Binary_' + column
                        self.binary_columns.append(new_column_name)
                        self.need_bin_int.append(new_column_name)
                        self.new_dataframe[new_column_name] = \
                            s.apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0).astype(int)

                    if 2 <= len(repeated_entries) <= 25:
                        new_column_name = 'Cate_' + column
                        self.categorical_columns.append(new_column_name)
                        self.need_int_encoding.append(new_column_name)
                        self.new_dataframe[new_column_name] = \
                            s.apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0).astype(int)

            else:
                # Fallback: treat as numerical (floats, booleans handled implicitly)
                self.numerical_columns.append(column)
                counts = s.value_counts()
                repeated_entries = counts[counts > threshold * len(s)].index.tolist()

                if len(repeated_entries) == 1:
                    new_column_name = 'Binary_' + column
                    self.binary_columns.append(new_column_name)
                    self.need_bin_int.append(new_column_name)
                    self.new_dataframe[new_column_name] = \
                        s.apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0).astype(int)

                if 2 <= len(repeated_entries) <= 25:
                    new_column_name = 'Cate_' + column
                    self.categorical_columns.append(new_column_name)
                    self.need_int_encoding.append(new_column_name)
                    self.new_dataframe[new_column_name] = \
                        s.apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0).astype(int)

        self._column_order = self.binary_columns + self.categorical_columns + self.numerical_columns

        # fit encoders
        encoders = dict()
        for column in self.binary_columns:
            s = self.new_dataframe[column]
            if pd.api.types.is_integer_dtype(s):
                encoders[column] = LabelEncoder().fit_bin_int(s.astype(int))
            else:
                # For object/categorical binaries, encode as strings
                encoders[column] = LabelEncoder().fit(s.astype(str))

        for column in self.categorical_columns:
            s = self.new_dataframe[column]
            if column in self.need_freq_encoding:
                encoders[column] = FreqLabelEncoder().fit(s.astype(str))
            elif column in self.need_int_encoding:
                encoders[column] = LabelEncoder().fit(s.astype(int))
            else:
                encoders[column] = LabelEncoder().fit(s.astype(str))
            self._cards.append(len(encoders[column]))

        for column in self.numerical_columns:
            encoders[column] = StandardScaler().fit(dataframe[column])

        self._embeds = [int(min(600, 1.6 * card ** .5)) for card in self._cards]
        self.encoders = encoders
        self.new_df = dataframe
        
        return self
    
    def transform(self):
        df = self.new_dataframe[self._column_order].copy()
        for column, encoder in self.encoders.items():
            if column in self.numerical_columns:
                df[column] = encoder.fit_transform(df[column])
            
            elif column in self.need_int_encoding:
                df[column] = encoder.fit_transform(df[column].astype(int))
            
            elif column in self.need_bin_int:
                df[column] = encoder.fit_int_transform(df[column].astype(int))
            
            else:
                df[column] = encoder.fit_transform(df[column].astype(str))
                
        df.columns = self._column_order

        return df.values

    def invert_fit(self, encoded_table):
        decoded_table = encoded_table[self._column_order].copy()
        for column, encoder in self.encoders.items():
            if column in self.numerical_columns:
                decoded_table[column] = StandardScaler().fit_invert(self.new_dataframe[column], encoded_table[column])
                
            elif column in self.binary_columns and pd.api.types.is_integer_dtype(self.new_dataframe[column]):
                decoded_table[column] = encoded_table[column].astype(int)
            
            elif column in self.need_int_encoding:
                decoded_table[column] = LabelEncoder().fit_invert(self.new_dataframe[column].astype(int), encoded_table[column])
            
            else:
                decoded_table[column] = LabelEncoder().fit_invert(self.new_dataframe[column].astype(str), encoded_table[column])
                
        return decoded_table
    
    @property
    def n_bins(self): return len(self.binary_columns)

    @property
    def n_cats(self): return len(self.categorical_columns)

    @property
    def n_nums(self): return len(self.numerical_columns)

    @property
    def cards(self): return self._cards

    @property
    def embeds(self): return self._embeds

    def datatype_info(self): return {'n_bins': self.n_bins, 'n_cats': self.n_cats, 'n_nums': self.n_nums, 'cards': self._cards}
    
    def column_name(self): return self._column_order


class TableDecoder:
    """Changes the output of the model to a table. It keeps the labels and the quantiles, and no training rows."""

    def __init__(self, org_df, threshold):
        parser = DataFrameParser().fit(org_df, threshold)
        self.columns = list(org_df.columns)
        self.column_order = parser.column_name()
        self.n_bins, self.n_cats, self.n_nums = parser.n_bins, parser.n_cats, parser.n_nums
        self.scalers, self.labels, self.repeated = {}, {}, {}
        for column in self.column_order:
            values = parser.new_dataframe[column]
            if column in parser.numerical_columns:
                scaler = StandardScaler()
                scaler.fit_transform(values)
                self.scalers[column] = scaler.normalizer
            elif column in parser.binary_columns and pd.api.types.is_integer_dtype(values):
                pass   # the label is the value
            else:
                # The position of a label is its number in the training (see LabelEncoder)
                self.labels[column] = list(set(values.astype(int if column in parser.need_int_encoding else str)))

        # The parser adds a column 'Cate_X' or 'Binary_X' for the repeated values of a numeric column 'X'.
        # Label 0 is "no repeated value", and label i is the i-th most frequent value.
        for prefix in ('Cate_', 'Binary_'):
            for helper in self.column_order:
                if isinstance(helper, str) and helper.startswith(prefix) and helper not in self.columns:
                    counts = org_df[helper[len(prefix):]].value_counts()
                    # The same rule as in DataFrameParser.fit(), so that the labels match
                    self.repeated[helper] = (helper[len(prefix):],
                                             counts[counts > threshold * len(org_df)].index.to_numpy().copy())

    def decode(self, gen_output):
        parts = []
        if self.n_bins:
            parts.append((torch.sigmoid(gen_output['bins'][:, :self.n_bins].detach()) > 0.5).float())
        if self.n_cats:
            parts.append(torch.stack([scores.detach().argmax(dim=1) for scores in gen_output['cats']], dim=1).float())
        if self.n_nums:
            parts.append(gen_output['nums'].detach())
        syn_df = pd.DataFrame(torch.cat(parts, dim=1).numpy(), columns=self.column_order)

        for column in self.column_order:
            if column in self.scalers:
                syn_df[column] = self.scalers[column].inverse_transform(syn_df[column].to_numpy().reshape(-1, 1))
            elif column in self.labels:
                syn_df[column] = np.array([self.labels[column][int(i)] for i in syn_df[column]])
            else:
                syn_df[column] = syn_df[column].astype(int)

        for helper, (column, values) in self.repeated.items():
            labels = syn_df[helper].to_numpy().astype(int)
            syn_df[column] = np.where(labels > 0, values[np.maximum(labels, 1) - 1], syn_df[column].to_numpy())
        return syn_df[self.columns]


def convert_to_table(org_df, gen_output, threshold):
    return TableDecoder(org_df, threshold).decode(gen_output)
