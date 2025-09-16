# Multilingual Small Language Model (SLM) - Methodology and Approach Documentation

**Project**: Kushagra Trivedi - LMA Mini Project
**Roll Number**: 2023101048
**Type**: Final Evaluation Documentation

---

## 📋 Project Overview

This document provides a comprehensive overview of the methodology, approach, and experiments conducted for the Multilingual Small Language Model (SLM) project. The project implements a complete pipeline for training a 150M parameter model across three languages: English, Hindi, and Mizo.

## 🎯 Core Approach

### 1. Multi-Phase Development Strategy

**Phase 1: Data Collection & Preprocessing**
- Curated multilingual datasets from verified sources
- Implemented streaming data processing for efficiency
- Applied consistent preprocessing across language boundaries

**Phase 2: Tokenizer Training**
- Designed 40k vocabulary SentencePiece tokenizer
- Balanced token distribution across languages
- Optimized for cross-lingual efficiency

**Phase 3: Model Pretraining**
- Implemented Qwen-3 inspired architecture
- Processed 2.8B tokens with proportional sampling
- Applied advanced optimization techniques

**Phase 4: Fine-tuning Specialization**
- Developed multi-faceted dataset generation approach
- Focused on logical and causal reasoning tasks
- Implemented systematic evaluation framework

**Phase 5: Comprehensive Evaluation**
- Multi-dimensional performance assessment
- Cross-lingual capability analysis
- Error pattern identification and categorization

---

## 🔬 Detailed Methodology

### Data Collection Strategy

#### English Language Data
- **Source**: AllenAI C4 dataset
- **Selection Criteria**: High-quality, diverse text spanning multiple domains
- **Processing**: Streaming approach to handle large-scale data
- **Volume**: Processed ~50% of training tokens

#### Hindi Language Data
- **Source**: AI4Bharat Sangraha verified dataset
- **Selection Criteria**: Verified, high-quality Devanagari text
- **Processing**: Specialized handling for Devanagari script
- **Volume**: Processed ~30% of training tokens

#### Mizo Language Data
- **Source**: Research datasets from academic studies
- **Selection Criteria**: Authentic Mizo language content
- **Processing**: Careful curation due to resource scarcity
- **Volume**: Processed ~20% of training tokens

### Tokenizer Design Philosophy

**SentencePiece BPE Selection Rationale:**
- **Cross-lingual Compatibility**: Handles multiple scripts efficiently
- **Subword Efficiency**: Optimal balance between vocabulary size and representation
- **Character Coverage**: 99.95% coverage ensures minimal information loss
- **Balanced Distribution**: Proportional representation across languages

**Vocabulary Composition Analysis:**
- English tokens: ~24,000 (60%) - Latin script dominance
- Hindi tokens: ~11,000 (27%) - Devanagari script representation
- Mizo tokens: ~2,800 (7%) - Specialized Latin-based tokens
- Numbers/Punctuation: ~2,200 (6%) - Shared across languages

### Model Architecture Design

**Qwen-3 Inspired Features:**
- **RoPE (Rotary Position Embedding)**: Enhanced positional understanding
- **GQA (Grouped Query Attention)**: Efficient attention computation
- **RMSNorm**: Stable normalization across layers
- **SwiGLU Activation**: Improved non-linear transformations
- **Weight Tying**: Parameter efficiency between embedding and output layers

**Architecture Specifications:**
- **Total Parameters**: 150M (optimal for resource constraints)
- **Layers**: 16 transformer blocks
- **Hidden Dimension**: 768
- **Attention Heads**: 12 (with 4 KV heads for efficiency)
- **Context Length**: 2048 tokens
- **Dropout**: 0.0 (no dropout for this scale)

### Training Strategy Implementation

#### Pretraining Optimization
- **Optimizer**: Hybrid Muon+AdamW for optimal convergence
- **Learning Rate Schedule**: Warmup + cosine decay (peak 3e-4)
- **Mixed Precision**: AMP for memory and speed efficiency
- **Gradient Accumulation**: Enabled for effective large batch training
- **Gradient Checkpointing**: Memory optimization for deeper networks

#### Language Sampling Strategy
- **Proportional Sampling**: Maintains target language ratios
- **Sampling Window**: 1000-sample window for ratio stability
- **Dynamic Scheduling**: Automatic adjustment for balanced representation

---

## 🧪 Experiments Conducted

### Experiment 1: Multilingual Tokenizer Training

**Objective**: Create efficient cross-lingual tokenization

**Methodology**:
1. Collected balanced corpus across three languages
2. Applied SentencePiece BPE with 40k vocabulary
3. Analyzed compression ratios and coverage statistics
4. Validated cross-lingual token efficiency

**Results**:
- English: 4.6 characters/token
- Hindi: 4.0 characters/token  
- Mizo: 3.8 characters/token
- Coverage: 99.95% across all languages

### Experiment 2: Streaming Multilingual Pretraining

**Objective**: Train robust multilingual representations

**Methodology**:
1. Implemented PackedDataset for efficient streaming
2. Applied proportional language sampling
3. Processed 2.8B tokens with gradient accumulation
4. Monitored convergence across validation sets

**Results**:
- Achieved stable convergence across languages
- Maintained proportional representation throughout training
- Demonstrated cross-lingual transfer capabilities

### Experiment 3: Fine-tuning Dataset Generation

This is where your innovative approach to dataset generation becomes crucial:

#### 3a. API-Based Logical Reasoning Generation (46-sarvam.py)

**Objective**: Generate high-quality logical reasoning examples

**Methodology**:
```python
# Key aspects of the 46-sarvam.py approach:
- Used Sarvam AI API for systematic generation
- Implemented prompt engineering for causal reasoning
- Generated both positive and negative reasoning cases
- Applied quality filtering and validation
```

**Innovation Points**:
- **Systematic Prompt Engineering**: Crafted specific instructions for logical reasoning
- **Balanced Case Generation**: 50% valid reasoning, 50% fallacies/invalid cases
- **Quality Control**: Multiple validation layers for generated content
- **Scalable Generation**: API-based approach allows large-scale data creation

**Generated Categories**:
- Valid syllogisms and deductive reasoning
- Causal chain analysis
- Logical fallacy identification
- Conditional reasoning scenarios

#### 3b. Sentence Unscrambling Tasks

**English Unscrambling (unscramble_english.py)**:
```python
# Methodology:
1. Extract sentences from HuggingFace Fineweb dataset
2. Apply sentence splitting with regex patterns
3. Scramble word order while preserving meaning
4. Create reconstruction tasks for syntactic learning
```

**Hindi Unscrambling (unscramble_hindi.py)**:
```python
# Specialized approach for Devanagari:
1. Source from AI4Bharat Sangraha dataset
2. Handle Hindi sentence boundaries (।!?)
3. Scramble while preserving grammatical particles
4. Generate syntax-focused training examples
```

**Purpose and Innovation**:
- **Syntactic Understanding**: Enhance sentence structure comprehension
- **Cross-lingual Syntax**: Compare syntactic patterns across languages
- **Active Learning**: Force model to understand word relationships
- **Scalable Generation**: Automated extraction and scrambling process

#### 3c. Merged Dataset Composition

**Dataset Integration Strategy**:
1. **API-generated samples**: ~3000 logical reasoning examples
2. **English unscrambling**: ~5000 syntactic examples
3. **Hindi unscrambling**: ~5000 syntactic examples
4. **Quality filtering**: Remove duplicates and low-quality samples
5. **Format standardization**: Consistent prompt-response structure

**Final Dataset Characteristics**:
- **Total Samples**: Present in `/Users/hellgamerhell/Downloads/Mini Project LMA/mini-project-slm-kushagratrivedi2005/finaleval/fine tuning/fine_tuned_data/merged_dataset.json`
- **Categories**: Logical reasoning, syntax reconstruction, causal analysis
- **Format**: JSON with category, prompt, and response fields
- **Quality**: Manually verified and algorithmically filtered

### Experiment 4: Fine-tuning Implementation

**Objective**: Adapt pretrained model for reasoning tasks

**Methodology**:
1. Load pretrained checkpoint with proper configuration extraction
2. Implement dataset loading with proper preprocessing
3. Apply supervised fine-tuning with cross-entropy loss
4. Monitor training progress with comprehensive logging

**Implementation Details** (from finetune_2.py):
- **Epochs**: 3 epochs for optimal convergence
- **Learning Rate**: Reduced from pretraining for stability
- **Batch Size**: Optimized for reasoning task performance
- **Loss Function**: Cross-entropy with ignore_index for padding
- **Evaluation**: Real-time generation examples during training

### Experiment 5: Comprehensive Evaluation Framework

**Objective**: Assess model performance across multiple dimensions

**Evaluation Metrics**:
1. **Perplexity**: Language modeling capability assessment
2. **BLEU Scores**: Generation quality measurement
3. **Exact Match Accuracy**: Precise response matching
4. **Character Error Rate**: Fine-grained error analysis
5. **Error Categorization**: Systematic failure mode analysis

**Evaluation Categories**:
- **Cross-lingual Performance**: Assessment across English, Hindi, Mizo
- **Task-specific Performance**: Reasoning and syntax reconstruction
- **Comparative Analysis**: Pretrained vs fine-tuned model comparison
- **Error Pattern Analysis**: Identification of common failure modes

---

## 📊 Innovation Highlights

### 1. Multi-Faceted Dataset Generation
- **API Integration**: Leveraged Sarvam AI for scalable content generation
- **Automated Synthesis**: Created thousands of examples without manual annotation
- **Quality Assurance**: Multiple validation layers ensure high-quality training data

### 2. Cross-lingual Tokenization Optimization
- **Balanced Representation**: Optimal distribution across diverse scripts
- **Efficiency Optimization**: Compression ratios optimized per language
- **Coverage Maximization**: 99.95% character coverage across languages

### 3. Streaming Training Pipeline
- **Memory Efficiency**: Handles large datasets without full loading
- **Proportional Sampling**: Maintains language balance throughout training
- **Dynamic Scheduling**: Adaptive sampling for optimal representation

### 4. Comprehensive Evaluation Framework
- **Multi-dimensional Assessment**: Beyond simple accuracy metrics
- **Error Pattern Analysis**: Systematic categorization of failure modes
- **Comparative Analysis**: Thorough before/after fine-tuning comparison

---

## 🎯 Key Contributions

1. **Methodology Innovation**: Multi-faceted approach to fine-tuning dataset generation
2. **Technical Implementation**: Robust streaming multilingual training pipeline
3. **Evaluation Framework**: Comprehensive assessment across multiple dimensions
4. **Cross-lingual Optimization**: Balanced tokenization and training for three diverse languages
5. **Scalable Generation**: API-based and automated dataset creation techniques

---

## 📈 Impact and Significance

This project demonstrates:
- **Feasibility** of training effective multilingual SLMs with limited resources
- **Innovation** in automated dataset generation for specialized tasks
- **Effectiveness** of balanced cross-lingual training approaches
- **Comprehensiveness** of evaluation frameworks for multilingual models

The methodology presented here provides a replicable framework for multilingual SLM development, particularly valuable for resource-scarce languages like Mizo.