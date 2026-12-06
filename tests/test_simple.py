"""Simple test to verify pytest is working"""

def test_simple():
    """A test that should always pass"""
    assert True

def test_math():
    """Another simple test"""
    assert 1 + 1 == 2

def test_string():
    """Test string operations"""
    s = "hello"
    assert s.upper() == "HELLO"