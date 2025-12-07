from binascii import Error # Add this import to catch the Error exception, new from template by Chris
from .setdata import X_diab, y_diab # I change to relative import for run tests manually
import pytest
from .. import GA # I change to relative import for run tests manually
import inspect

def test_output():
    result1 = GA.select(X_diab, y_diab)
    assert isinstance(result1, dict)
    assert 'selected' in result1.keys() and 'R2' in result1.keys() and 'R2pen' in result1.keys()
    
    result2 = GA.select(X_diab, y_diab, penalty=0.1)
    assert isinstance(result2, dict)

def test_bad_input():
    with pytest.raises(Error):
        GA.select(y_diab, X_diab)

        
def test_req_args():
    sig = inspect.signature(GA.select)
    assert "pop_size" in sig.parameters
    assert "n_gen" in sig.parameters
