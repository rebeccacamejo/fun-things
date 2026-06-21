"""
Generates 50 synthetic documents covering diverse topics.

Interview note: Using varied domains (science, history, tech, art) ensures
retrieval tasks are non-trivial — if all docs were about the same topic,
any retrieval method would score perfectly.
"""

DOCUMENTS = [
    # Science — Physics
    "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse at the end of their life cycle. The boundary around a black hole beyond which escape is impossible is called the event horizon.",
    "Quantum entanglement is a phenomenon where two particles become correlated such that the state of one instantly influences the other, regardless of distance. Einstein famously called this 'spooky action at a distance.' It is a core resource in quantum computing and quantum cryptography.",
    "The Higgs boson, discovered at CERN in 2012, is the particle associated with the Higgs field, which gives mass to fundamental particles. Its discovery confirmed the final missing piece of the Standard Model of particle physics.",
    "Thermodynamics describes how energy moves through systems. The second law states that entropy — disorder — always increases in a closed system. This is why heat flows from hot to cold, and why perpetual motion machines are impossible.",
    "General relativity, proposed by Einstein in 1915, describes gravity as the curvature of spacetime caused by mass and energy. It predicts phenomena like gravitational waves, which were first directly detected by LIGO in 2016.",

    # Science — Biology
    "CRISPR-Cas9 is a molecular tool that allows scientists to edit DNA sequences with high precision. Derived from a bacterial immune system, it uses a guide RNA to direct the Cas9 enzyme to a specific location in the genome where it makes a cut.",
    "Mitochondria are organelles found in eukaryotic cells that produce ATP through cellular respiration. They have their own DNA, supporting the endosymbiotic theory that they were once free-living bacteria absorbed by ancestral cells.",
    "Epigenetics studies heritable changes in gene expression that do not involve changes to the DNA sequence. Methylation of DNA or modification of histone proteins can silence or activate genes and can be influenced by environment and lifestyle.",
    "The human microbiome consists of trillions of microorganisms — bacteria, fungi, and viruses — that live in and on the body. The gut microbiome in particular plays roles in digestion, immune regulation, and even mental health via the gut-brain axis.",
    "Neuroplasticity is the brain's ability to reorganize itself by forming new neural connections throughout life. It underlies learning, memory, and recovery from brain injury. Long-term potentiation is the primary cellular mechanism behind this process.",

    # Science — Chemistry
    "Catalysts speed up chemical reactions by lowering the activation energy without being consumed in the process. Enzymes are biological catalysts. Industrial catalysts like platinum and palladium are used in catalytic converters and fuel cells.",
    "Polymers are large molecules made of repeating subunit chains called monomers. Natural polymers include DNA, proteins, and cellulose. Synthetic polymers — plastics — have transformed manufacturing but pose significant environmental challenges.",
    "Electrochemistry studies the relationship between electrical energy and chemical reactions. Batteries store chemical energy and convert it to electricity via redox reactions. Lithium-ion batteries power most modern portable electronics.",
    "Chirality describes molecules that are non-superimposable mirror images of each other, like left and right hands. In pharmacology, different enantiomers of the same drug can have drastically different biological effects.",
    "The pH scale measures the acidity or alkalinity of a solution, ranging from 0 (highly acidic) to 14 (highly basic), with 7 being neutral. Blood maintains a tightly regulated pH of 7.35–7.45; deviations cause acidosis or alkalosis.",

    # Technology — AI/ML
    "Transformer models, introduced in the 2017 paper 'Attention Is All You Need,' use self-attention mechanisms to process sequences in parallel rather than sequentially. They form the backbone of large language models like GPT and BERT.",
    "Reinforcement learning trains agents to make decisions by rewarding desired behaviors and penalizing undesired ones. AlphaGo used deep reinforcement learning combined with Monte Carlo tree search to defeat world champion Go players.",
    "Federated learning allows machine learning models to be trained across many devices without sharing raw data. Each device trains locally and sends only model updates to a central server, preserving privacy.",
    "Diffusion models generate images by learning to reverse a gradual noising process. Given a noisy image, the model is trained to predict the added noise at each step, enabling high-quality image synthesis. Stable Diffusion uses this approach.",
    "Retrieval-Augmented Generation (RAG) enhances language model outputs by first retrieving relevant documents from a knowledge base and conditioning the generation on those documents. This reduces hallucination and allows up-to-date information.",

    # Technology — Software Engineering
    "Microservices architecture decomposes an application into small, independently deployable services that communicate over APIs. This enables teams to develop, deploy, and scale services independently but introduces operational complexity.",
    "Event sourcing stores the state of an application as a sequence of immutable events rather than the current state. The current state is derived by replaying events. This provides a full audit log and enables temporal queries.",
    "Kubernetes orchestrates containerized applications across clusters of machines, handling deployment, scaling, and self-healing. It abstracts infrastructure and provides declarative configuration through YAML manifests.",
    "CAP theorem states that a distributed system can only guarantee two of three properties simultaneously: Consistency, Availability, and Partition tolerance. Most distributed databases make explicit trade-offs between these properties.",
    "WebAssembly (WASM) is a binary instruction format that runs in browsers at near-native speed. It allows code written in languages like C, Rust, and Go to run in web environments, enabling compute-intensive applications on the web.",

    # Technology — Security
    "Zero-knowledge proofs allow one party to prove to another that a statement is true without revealing any information beyond the truth of the statement itself. They are foundational in privacy-preserving cryptographic protocols.",
    "SQL injection is an attack where malicious SQL code is inserted into input fields, allowing attackers to manipulate database queries. It remains one of the most common web vulnerabilities and is prevented by parameterized queries.",
    "Transport Layer Security (TLS) encrypts communication between clients and servers. TLS 1.3, released in 2018, removed legacy cipher suites and reduced the handshake to one round trip, improving both security and performance.",
    "Supply chain attacks target software dependencies rather than the application itself. The SolarWinds attack in 2020 compromised thousands of organizations by injecting malicious code into a widely-used IT monitoring software update.",
    "Side-channel attacks exploit information leaked by the physical implementation of a system, such as timing, power consumption, or electromagnetic emissions, rather than weaknesses in the algorithm itself.",

    # History
    "The Silk Road was a network of trade routes connecting China to the Mediterranean, active from roughly 200 BCE to 1450 CE. It facilitated not only the exchange of goods like silk, spices, and precious metals but also the spread of religions, ideas, and diseases.",
    "The printing press, invented by Gutenberg around 1440, democratized access to information by making books affordable. It accelerated the Protestant Reformation, the Scientific Revolution, and the standardization of European languages.",
    "The Industrial Revolution began in Britain in the late 18th century and transformed economies from agrarian to manufacturing-based. Steam power, mechanized textile production, and the railway system were its defining innovations.",
    "The Berlin Conference of 1884–1885 formalized the 'Scramble for Africa' among European powers. African nations were partitioned with little regard for existing ethnic or cultural boundaries, with consequences that persist today.",
    "The Cold War (1947–1991) was a geopolitical tension between the US and USSR characterized by proxy wars, nuclear arms races, and ideological competition. The Cuban Missile Crisis of 1962 brought the world closest to nuclear conflict.",

    # Art & Culture
    "Impressionism emerged in 19th-century France as a reaction against academic painting. Artists like Monet, Renoir, and Degas captured fleeting moments and the effects of light using loose brushstrokes and vibrant colors.",
    "Jazz developed in New Orleans in the early 20th century, blending African rhythms, blues, and European harmonic structures. It is characterized by improvisation, syncopation, and swing. Louis Armstrong and Duke Ellington were pioneering figures.",
    "Magical realism is a literary genre where fantastical elements are presented in an otherwise realistic setting. Associated with Latin American literature, Gabriel García Márquez's 'One Hundred Years of Solitude' is its most celebrated work.",
    "The Bauhaus school (1919–1933) united fine art and functional design, seeking to bring artistic quality to everyday objects. Its approach — form follows function — profoundly influenced modern architecture, graphic design, and typography.",
    "Hip-hop emerged in the South Bronx in the 1970s as a cultural movement encompassing DJing, MCing, breakdancing, and graffiti art. It has since become the world's most commercially dominant music genre.",

    # Mathematics
    "Gödel's incompleteness theorems (1931) prove that in any sufficiently powerful formal system, there exist true statements that cannot be proved within that system. This shattered the hope of finding a complete and consistent foundation for all mathematics.",
    "The P vs NP problem asks whether every problem whose solution can be quickly verified can also be quickly solved. It is the most famous unsolved problem in computer science and has profound implications for cryptography and optimization.",
    "Fourier transforms decompose a function into its constituent frequencies. They are essential in signal processing, image compression (JPEG uses the related DCT), audio engineering, and solving partial differential equations.",
    "Graph theory studies networks of nodes (vertices) and edges. It underpins social network analysis, routing algorithms, circuit design, and epidemiology. The Seven Bridges of Königsberg problem founded the field in 1736.",
    "Bayesian inference updates the probability of a hypothesis as new evidence is acquired. It contrasts with frequentist statistics by treating probability as a degree of belief rather than a long-run frequency.",

    # Environment & Earth Science
    "The carbon cycle describes the movement of carbon through the atmosphere, oceans, land, and living organisms. Human fossil fuel combustion has accelerated this cycle, increasing atmospheric CO2 and driving climate change.",
    "Ocean acidification occurs when CO2 dissolves in seawater, forming carbonic acid and lowering pH. This threatens marine organisms with calcium carbonate shells and skeletons, including coral reefs and mollusks.",
    "Permafrost is ground that remains frozen for at least two consecutive years. It covers about 25% of the Northern Hemisphere's land area and stores vast amounts of organic carbon. Thawing permafrost releases methane, a potent greenhouse gas.",
    "The ozone layer in the stratosphere absorbs most of the Sun's ultraviolet radiation. Chlorofluorocarbons (CFCs) catalytically destroy ozone molecules. The 1987 Montreal Protocol successfully phased out CFCs, and the ozone layer is slowly recovering.",
    "Plate tectonics describes the movement of large pieces of Earth's lithosphere. Colliding plates form mountains, separating plates create ocean ridges, and subducting plates cause earthquakes and volcanoes. It explains the distribution of continents over geological time.",
]


def get_documents():
    return DOCUMENTS


if __name__ == "__main__":
    print(f"Total documents: {len(DOCUMENTS)}")
    for i, doc in enumerate(DOCUMENTS, 1):
        print(f"\n[{i}] {doc[:80]}...")
