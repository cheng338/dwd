Welcome to dwd's documentation!
===============================

This package provides linear and kernel distance-weighted discrimination
with scikit-learn-compatible estimators. The kernel estimator offers checked
full-kernel numerical backends with an unregularized intercept. Reference
computation is private validation machinery, not a public estimator option.

Start with :meth:`dwd.gen_dwd.GenDWD.fit` and
:meth:`dwd.gen_dwd.GenDWD.predict` for a linear classifier, or
:meth:`dwd.gen_kern_dwd.KernGDWD.fit` and
:meth:`dwd.gen_kern_dwd.KernGDWD.predict` for a kernel classifier.
The :download:`README <../README.md>` includes installation instructions and
a held-out example for both classifiers.

* :download:`Choosing options <choosing_options.md>` covers tuning,
  parameter search and saving fitted models.
* The :download:`kernel guide <kernel_dwd.md>` explains objectives,
  stopping rules and numerical controls.
* The :download:`shared-fold search guide <shared_fold_search.md>` describes
  fold reuse and process-worker behavior.
* The :download:`developer reference <developer_reference.md>` covers the
  equations and private numerical checks.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   solvers

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
