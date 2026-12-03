DWD Classifiers
===============

.. autoclass:: dwd.socp_dwd.DWD

.. automethod:: dwd.socp_dwd.DWD.fit

.. automethod:: dwd.socp_dwd.DWD.predict

.. automethod:: dwd.socp_dwd.DWD.decision_function

.. autoclass:: dwd.gen_dwd.GenDWD

.. automethod:: dwd.gen_dwd.GenDWD.fit

.. automethod:: dwd.gen_dwd.GenDWD.predict

   Return one training-class label for each query row. Positive decision
   values select ``classes_[1]`` and zero or negative values select ``classes_[0]``.

.. autoclass:: dwd.gen_kern_dwd.KernGDWD

.. automethod:: dwd.gen_kern_dwd.KernGDWD.fit

.. automethod:: dwd.gen_kern_dwd.KernGDWD.predict

The classifiers' ``score(X, y)`` returns the fraction of correctly predicted
labels and preserves exact class identities, including large integer IDs.
Passing ``sample_weight`` to ``score`` gives weighted accuracy. The classifiers
support scikit-learn's `metadata-routing interface <https://scikit-learn.org/stable/metadata_routing.html>`_.

Omit ``sample_weight`` from fitting and standalone-solver calls, even when its
value is ``None``. See the
:download:`fitting and conic persistence guide <fitting_and_conic_persistence.md>`
for argument boundaries, metadata migration, solver diagnostics and saving
fitted conic problems.

Cross-validation
----------------

.. autoclass:: dwd.gen_dwd.GenDWDCV

.. autoclass:: dwd.gen_kern_dwd.KernGDWDCV
