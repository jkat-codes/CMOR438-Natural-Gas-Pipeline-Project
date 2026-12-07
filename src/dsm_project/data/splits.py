'''
Time-ordered train/validation/test partitions.

If we were to randomly partition for the sets mentioned above, there would be time leakage -> data leakage. 
We must split the data in the order that the events occurred: train on the past, apply to new reports. 

An incident at exactly 'validation_start' is in the validation period, same applies for the other splits. 
'''

from __future__ import annotationst

import datetime as dt
from dataclasses import dataclass
import pandas as pd
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset