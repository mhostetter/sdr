Documentation
=============

The :obj:`sdr` documentation is generated with `Sphinx <https://www.sphinx-doc.org/en/master/>`_ and the
`Sphinx Immaterial <https://jbms.github.io/sphinx-immaterial/>`_ theme.

Install
-------

The documentation dependencies are stored in `docs/requirements.txt`.

.. literalinclude:: ../requirements.txt
   :caption: docs/requirements.txt

Install the documentation dependencies by passing the `-r` switch to `pip install`.

.. code-block:: console

   $ python3 -m pip install -r docs/requirements.txt

Build the docs
--------------

The documentation is built by running the `sphinx-build` command.

.. code-block:: console

   $ sphinx-build -b dirhtml -v docs/ docs/build/

The HTML output is located in `docs/build/`.
The home page is `docs/build/index.html`.

Serve the docs
--------------

Since the site is built to use directories (`*/getting-started/` not `*/getting-started.html`),
it is necessary to serve the webpages locally with a webserver.
This is easily done using the built-in Python `http` module.

.. code-block:: console

   $ python3 -m http.server 8080 -d docs/build/

The documentation is accessible from a web browser at `http://localhost:8080/`.

Release notes
-------------

For each user-facing change, add a Markdown file in ``changes/``. Use an issue number
(``471.fix.md``) or a unique description prefixed with ``+`` (``+biawgn-capacity.fix.md``).
Use separate fragments for changes in different categories. The supported suffixes, in display
order, are ``.breaking.md``, ``.feature.md``, ``.performance.md``, ``.change.md``, ``.fix.md``,
and ``.docs.md``. For internal work such as tests or CI, request the ``skip-news`` label.
Maintainers should create this label once under Issues on GitHub.

Write one entry without a heading or leading bullet. Towncrier adds the bullet and links numbered
issues at the end of the first paragraph. For example, ``changes/+biawgn-capacity.fix.md`` might contain

.. code-block:: markdown

   Fixed `biawgn_capacity()` raising `IndexError` for scalar inputs.

Write additional paragraphs, lists, tables, and fenced code blocks as ordinary Markdown.
Start with a paragraph and leave a blank line between blocks. Towncrier adds two spaces to each nonblank continuation
line so the entire fragment stays inside one bullet. Only add indentation required by the
Markdown itself, such as indentation within a code example.

Use Python 3.11 or newer with the documentation requirements. Run ``towncrier build --draft --version unreleased``
from the repository root to preview the entries. Sphinx regenerates ``docs/release-notes/unreleased.md``
during the docs build. Never edit or commit that generated file.

Preparing a release
~~~~~~~~~~~~~~~~~~~

On a release branch from ``develop`` with tags and full history, commit all fragments first.
Run the following from the repository root, replacing the example version.

.. code-block:: console

   $ python scripts/prepare_release.py 0.0.31
   $ python scripts/prepare_release.py --github v0.0.31

The first command appends a section to ``v0.0.md`` and removes the consumed fragments.
For a new series it creates a page and adds it to the documentation index. Keep sections in ascending
order in the source. Sphinx displays the newest first. Review the UTC date, edit the prose, and
check suggested authors and co-authors since the previous tag. Add missing profile links manually.
The second command previews the GitHub draft from the edited section. Build the docs, then commit
the versioned notes, any index change, and fragment deletions together in the release PR to ``main``.
