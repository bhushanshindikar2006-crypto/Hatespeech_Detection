"""
Visualization module initialization
"""

from .plotter import Plotter

try:
    from .dashboard import InteractiveDashboard, DashboardExporter
except ImportError:
    InteractiveDashboard = None
    DashboardExporter = None

__all__ = ['Plotter', 'InteractiveDashboard', 'DashboardExporter']
