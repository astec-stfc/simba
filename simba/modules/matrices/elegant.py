import os
from simba._compat import deprecated_kwargs
from ..sdds_file import SDDSFile


def read_elegant_matrix_files(self, filename, reset=True):
    if isinstance(filename, (list, tuple)):
        for f in filename:
            read_elegant_matrix_files(self, f, reset=False)
    elif os.path.isfile(filename):
        pre, ext = os.path.splitext(filename)
        self.sddsindex += 1
        elegant_object = SDDSFile(index=(self.sddsindex))
        elegant_object.read_file(pre + ".flr")
        elegant_object.read_file(pre + ".mat")
        elegant_data = elegant_object.columns()
        update_arrays(self, elegant_data, reset=reset)
        elegant_data = elegant_object.parameters()
        update_arrays(self, elegant_data, reset=reset)


@deprecated_kwargs(elegantData="elegant_data")
def update_arrays(self, elegant_data, reset=True):
    if reset:
        [delattr(self, k) for k in elegant_data if hasattr(self, k)]
    [
        (
            self.append(k, v.data)
            if hasattr(self, k)
            else self.initialize_array(k, v.data, units=v.unit)
        )
        for k, v in elegant_data.items()
    ]
