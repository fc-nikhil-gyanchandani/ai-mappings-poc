# Data Mapping and Processing Pipeline

This Streamlit application provides a user interface for a multi-step data processing and mapping pipeline. It allows users to preprocess raw data, generate mappings using an AI model, extract data based on these mappings, and finally transform the data into a staging format.

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- `pip` for package management

### 1. Clone the Repository

If you haven't already, clone the repository to your local machine:

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment to manage project dependencies.

**On Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate
```

**On macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install the required Python packages using the `requirements.txt` file:

```bash
pip install -r requirements.txt
pip install streamlit
```
*Note: `streamlit` is required to run the application.*

### 4. Set Up Environment Variables

This application requires an OpenAI API key to function correctly.

1.  Create a file named `.env` in the `project_root/project_root` directory.
2.  Add your OpenAI API key to the `.env` file as follows:

    ```
    OPENAI_API_KEY="your-openai-api-key"
    ```

    The application will load this variable. Note: The `.env` file provided has a placeholder key, you may need to replace it with a valid one.

## Running the Application

Once you have completed the setup steps, you can run the Streamlit application.

Navigate to the `project_root/project_root` directory in your terminal and run the following command:

```bash
streamlit run streamlit_app.py
```

This will start the Streamlit server and open the application in your default web browser.

## Project Structure

-   `streamlit_app.py`: The main entry point for the Streamlit application.
-   `src/`: Contains the core logic for preprocessing, extraction, and transformation.
-   `adapter_v2/`: Contains the AI mapping logic.
-   `data/`: Holds input, preprocessed, and output data.
-   `config/`: Contains configuration files for mappings and transformations.
-   `schemas/`: Contains the YAML schema definitions for the data.
-   `requirements.txt`: A list of Python packages required for the project.
-   `.env`: For storing environment variables like API keys.
