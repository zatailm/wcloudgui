"""Texts of the About and Info windows (plain HTML, so they can be read and edited here)"""

PRE = "background-color:#f4f4f4; color:black; padding:8px;"

ABOUT_HTML = """
<html>
<body style="font-family: Arial, sans-serif; padding: 10px;">
<div style="text-align:center">
<img src="{logo_path}" width="100" height="100" alt="Textplora logo">
<h2>Textplora</h2>
<p><b>Version:</b> {version}</p>
<p>&copy; 2025 M. Adib Zata Ilmam</p>
</div>
<hr>
<p>Textplora (formerly WCGen) is a desktop application for exploring text: word clouds, text
statistics, sentiment, topics, keywords and summaries, for English and Indonesian text.</p>
<p>Text is processed on your own computer. The results are aids for reading and analysis, not
findings in themselves: compare them with your own coding in the <b>Validation</b> tab, and report the
method and settings printed in each report.</p>
<hr>
<p><b>Methods</b></p>
<ul>
<li>Sentiment: VADER (Hutto &amp; Gilbert, 2014), TextBlob, Flair (Akbik et al., 2019), InSet lexicon
(Koto &amp; Rahmaningtyas, 2017), IndoRoBERTa (Wongso, 2023).</li>
<li>Topics: LDA and NMF (scikit-learn). Keywords: TF-IDF, YAKE, RAKE. Summaries: LSA (sumy).</li>
<li>Validation: accuracy, precision, recall, F1, Cohen's kappa, McNemar test.</li>
</ul>
<p><b>Main libraries:</b> PySide6, matplotlib, wordcloud, scikit-learn, NLTK, pandas, PyTorch,
transformers, Flair, vaderSentiment, TextBlob, sumy, YAKE, rake-nltk, Pillow.</p>
<p>Each mode has an <b>Info</b> button that describes how it works and what it cannot do.
References, licences of the components and the privacy notes are in the files
LISENSI_DAN_KUTIPAN.txt and PRIVASI.txt in the program folder.</p>
<p><b>Reading the results:</b> every result is an automatic estimate. Each report ends with a validity note; see also the Info buttons and the Validation tab.</p>
<hr>
<div style="text-align:center">
<p><b>GitHub Repository:</b><br>
<a href="https://github.com/zatailm/wcloudgui">https://github.com/zatailm/wcloudgui</a></p>
<p><b>License:</b> free software under the GNU General Public License v3 (GPLv3), without warranty.<br>
<a href="https://www.gnu.org/licenses/gpl-3.0.html">GNU GPLv3</a> &middot; full text in the file LICENSE</p>
</div>
</body>
</html>
"""

SENTIMENT_INFO_HTML = f"""
<h2>Sentiment analysis modes</h2>
<p>No mode is best for every text. Each one was built for a particular kind of text and has known
limits. A label is the suggestion of a method, not a fact about the text: code a sample by hand and
compare it with the <b>Validation</b> tab before relying on a mode.</p>

<h3>How a label is decided</h3>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Mode</th><th>Score</th><th>Label</th></tr>
<tr><td>TextBlob</td><td>polarity, -1 to 1</td><td>positive at +t or above, negative at -t or below, otherwise
neutral. t is the <b>Neutral threshold</b> (default 0.1, a choice of Textplora).</td></tr>
<tr><td>VADER</td><td>compound, -1 to 1</td><td>same rule; default t = 0.05, the value suggested by the
VADER authors.</td></tr>
<tr><td>Flair</td><td>model confidence</td><td>the model's own label; no neutral threshold.</td></tr>
<tr><td>InSet</td><td>sum of word weights divided by 5 times the number of matched words, -1 to 1</td>
<td>positive above +b, negative below -b; b is the <b>Neutral band</b> in InSet Rules. At the default
b = 0 a sentence is neutral only when its weights sum to exactly zero or no word matched.</td></tr>
<tr><td>IndoRoBERTa</td><td>model confidence (negative for negative labels, 0 for neutral)</td>
<td>the model's own label.</td></tr>
</table>
<p>Thresholds and rules you change are recorded in the report and in the exported table.</p>

<h2>English text</h2>
<p>TextBlob, VADER and Flair read <b>English only</b>. The text is not translated and not sent
anywhere; other languages are refused.</p>

<h3>TextBlob</h3>
<p>Word-list method (the Pattern library's analyzer): a small list of words, centred on adjectives and
adverbs, each with a polarity from -1 to 1; the polarity of a text is derived from the listed words it
contains. It also gives a subjectivity score from 0 (objective) to 1 (subjective). Fast and easy to
trace. Words outside the list count for nothing, context and sarcasm are not understood, and the
result for a long text tends towards zero.</p>

<h3>VADER</h3>
<p>Word list plus rules, built and tested by its authors on social-media text (Hutto &amp; Gilbert,
2014). The rules cover punctuation, capital letters, intensifiers, negation and "but". The compound
score summarises the whole text. English only; on long documents the compound score tends towards -1
or 1, so read the sentence distribution as well.</p>

<h3>Flair</h3>
<p>A neural classifier. The default English model (DistilBERT embeddings, trained on a mix of corpora,
mainly movie and product reviews, according to the Flair documentation) assigns one of two labels,
positive or negative, with a confidence, so it has no neutral class. Textplora applies it to the
<b>whole text as one unit</b>. It needs a one-time download of about 253 MB and more memory and time than the word-list
methods. A neural model reads context better than a word list, but how well it fits your text is
something to check, not assume.</p>

<h2>Indonesian text</h2>
<p>Both modes score each sentence separately. Indonesian text must be set as Text Language on the
Data tab.</p>

<h3>Indonesia (InSet Lexicon)</h3>
<p>Word-list method with weights from -5 to +5 (Koto &amp; Rahmaningtyas, 2017), built for Indonesian
microblog text. Fast and traceable: the report shows which words counted. It also gives weights to
common words such as "saya" or "yang", so plain factual sentences can come out positive or negative.
Context and sarcasm are not understood. The lexicon is downloaded once (less than 1 MB) from the
authors' repository.</p>
<p>Negators, soft negators, contrast words, ignored words, their multipliers and the neutral band
are <b>Textplora's own heuristics</b>, not part of InSet. Edit them under <b>InSet Rules</b>; the
report states whether the defaults were used.</p>

<h3>Indonesia (IndoRoBERTa)</h3>
<p>A language model (w11wo/indonesian-roberta-base-sentiment-classifier) fine-tuned from Indonesian
RoBERTa on SmSA, a set of Indonesian comments and reviews. It gives positive, neutral or negative
with a confidence, and reads context better than a word list. Its author reports an accuracy of
94.4% (macro-F1 92.4%) on the evaluation part of SmSA; that is a different kind of text from yours,
so check it on your own text. Confidence is not accuracy. Training on reviews does not guarantee a fit
with formal documents or specialised vocabulary. A one-time
download of about 500 MB is needed; sentences longer than 512 tokens are cut.</p>

<h2>Custom lexicons and models</h2>
<p>In lexicon files, one entry per line, the word and its value separated by a tab or space. A line
starting with "# " is a comment, and " # ..." after an entry is ignored.</p>
<h3>VADER (Custom Lexicon)</h3>
<p>Your entries are added to VADER's own lexicon and replace entries for the same word. VADER's
values run roughly from -4 to +4. Lines that are not "word number" are ignored.</p>
<pre style="{PRE}">
excellent   2.5
awful      -2.5
</pre>
<h3>TextBlob (Custom Lexicon)</h3>
<p>Replaces TextBlob's own list. Besides values, a word can be marked as a negation or as an
intensifier; both act on the word that follows. If any value lies beyond -1 to 1, polarity is divided
by the largest absolute value, and the report says so.</p>
<pre style="{PRE}">
excellent   1.5
awful      -1.5
not        negation         # reverses the next word
very       intensifier:1.7  # multiplies the next word
</pre>
<h3>Flair (Custom Model)</h3>
<p>A Flair text classifier saved as a <b>.pt</b> file that the installed Flair version can load. Labels
named positive, negative or neutral (also pos, neg, neu, positif, negatif, netral) are recognised; any
other label is shown unchanged. The model is applied to the whole text.</p>
<h3>Reading the results with care</h3>
<ul>
<li>A label is an automatic estimate, not the truth. Its accuracy depends on the type of text, the language and the mode.</li>
<li>Lexicon modes (InSet, TextBlob, VADER) only see words that are in their dictionaries; context and sarcasm are largely lost. Model modes (IndoRoBERTa, Flair) learn from the texts they were trained on, so formal text such as policy documents or interview transcripts may be read less well than the comments and reviews they were trained on.</li>
<li>VADER, TextBlob and Flair are meant for English text; InSet and IndoRoBERTa for Indonesian.</li>
<li>Neutral thresholds and ranges are choices, not facts: changing them changes the results.</li>
<li>Before reporting results, check a sample by reading it, or compare it with your own manual coding in the Validation tab. Do not use the labels to judge individuals.</li>
</ul>
"""

TOPIC_INFO_HTML = """
<h2>Topic modeling</h2>
<p>Topic modeling looks for groups of words that tend to occur together. The groups are statistical
patterns in <i>this</i> text. They are not categories that exist in the world, and Textplora does not
name them: you read the leading terms and the example sentences and decide what, if anything, each
topic means.</p>

<h3>What is analysed</h3>
<ul>
<li>Each sentence (or each line, if "One line = one unit" is on) is one document. Very short units
give the method little to work with.</li>
<li>Words are lower-cased; stopwords are removed (NLTK list for the Text Language, plus any stopwords
you add on the Data tab). Words are <b>not</b> reduced to their base form, so "membaca" and "dibaca"
count as different words.</li>
<li>Only the 1,000 most frequent words are kept. The report states the vocabulary size.</li>
</ul>

<h3>Methods</h3>
<p><b>LDA</b> (Blei et al., 2003): a probabilistic model on word counts. Each topic is a distribution
over words. Online learning, 20 passes.</p>
<p><b>NMF</b> (Lee &amp; Seung, 1999): factorises a TF-IDF matrix into topics and weights. Up to 500
iterations. The number of topics cannot exceed the number of units or words.</p>
<p>Neither method is better in general; with the same text they often give different topics. Comparing
both is informative. The random seed is fixed (42) and printed, so a run can be repeated.</p>

<h3>Number of topics</h3>
<p>There is no automatic choice. Try several values and compare how interpretable the topics are and
their coherence. A small number gives broad topics; a large number splits them and can produce topics
that are not meaningful.</p>

<h3>Reading the results</h3>
<ul>
<li><b>Sentences / Share:</b> a sentence is counted under its highest-weighted topic. Sentences with
no usable word are not assigned.</li>
<li><b>Term weight:</b> the weight of the word within the topic.</li>
<li><b>Coherence (UMass):</b> a score on the ten leading terms; values closer to zero mean the terms
appear together in more sentences. It is computed on the same text and is only a guide. Use it to
compare settings on one text, not texts with each other, and do not treat it as proof that a topic
is valid.</li>
</ul>
<p>With fewer than 100 usable sentences the report warns that the topics are exploratory.</p>
<h3>Reading the results with care</h3>
<ul>
<li>You choose the number of topics, and a topic label is your own interpretation of its terms and sentences.</li>
<li>Topic models need many documents; with few, treat the topics as exploratory. Results can change when the settings or stopwords change, so compare several settings.</li>
<li>Check each topic by reading the sentences assigned to it. Do not use the results to judge individuals.</li>
</ul>
"""

KEYWORD_INFO_HTML = """
<h2>Keyword extraction</h2>
<p>The three methods answer slightly different questions, so their lists differ and their scores
cannot be compared with each other. Choose by what you need, and check the list against the text.</p>

<h3>TF-IDF</h3>
<p>Each sentence (or line) is a document. A word's score is its average TF-IDF weight over all
sentences; higher is more prominent. Single words only, no stemming, stopwords removed. Words that
occur in few sentences get more weight, so a word repeated across many sentences is down-weighted:
it ranks the words that stand out between sentences, not simply the most frequent ones.</p>

<h3>YAKE</h3>
<p>Yet Another Keyword Extractor (Campos et al., 2020). Unsupervised and based on one text: it uses
where a word appears, how often, how it is spread over the sentences and which words surround it.
Phrases of up to two words; the language is the Text Language. <b>A lower score means a more
relevant keyword.</b></p>

<h3>RAKE</h3>
<p>Rapid Automatic Keyword Extraction (Rose et al., 2010). Splits the text at stopwords and
punctuation and scores each candidate phrase by the degree of its words divided by their frequency.
It tends to favour long phrases, and its result depends strongly on the stopword list. A higher score
ranks higher.</p>

<h3>Notes</h3>
<ul>
<li>Stopwords come from the NLTK list for the Text Language plus the stopwords you add on the Data
tab. Add words that are frequent in your material but carry no meaning for your question.</li>
<li>"Occurrences" and "Sentences" count exact matches of the keyword; inflected forms are not
counted.</li>
<li>Keywords are a way into the text, not a summary of it. Read the example sentences.</li>
</ul>
<h3>Reading the results with care</h3>
<ul>
<li>Keyword methods are statistics about words and how often they occur, not an understanding of meaning.</li>
<li>Different methods give different lists; the choice of stopwords changes them too. Check the list against the text and report the method and settings.</li>
</ul>
"""

MODE_HINTS = {
    "TextBlob": "Word-list method. English text only.",
    "TextBlob (Custom Lexicon)": "Your own word list replaces TextBlob's. Load it first (see Info for the format). English text only.",
    "VADER": "Word list with rules, built for social-media text. English text only.",
    "VADER (Custom Lexicon)": "Your own entries are added to VADER's lexicon. Load them first (see Info for the format). English text only.",
    "Flair": "Neural model applied to the whole text. English only. One-time download of about 253 MB.",
    "Flair (Custom Model)": "Your own Flair classifier (.pt file). Load it first. Applied to the whole text.",
    "Indonesia (InSet Lexicon)": "Word-list method for Indonesian text. Rules are editable under InSet Rules. One-time download of less than 1 MB.",
    "Indonesia (IndoRoBERTa)": "Language model for Indonesian text. One-time download of about 500 MB.",
}

from .i18n import LANG  # noqa: E402  (the language is fixed at start-up)
if LANG == "id":
    from .infotext_id import ABOUT_HTML, KEYWORD_INFO_HTML, MODE_HINTS, SENTIMENT_INFO_HTML, TOPIC_INFO_HTML  # noqa: E402,F811
