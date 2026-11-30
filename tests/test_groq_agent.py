from types import SimpleNamespace as NS
from tweet_sentiment.groq_agent import run_agent

class Call:
    id = 'call1'
    function = NS(name='predict', arguments='{}')
    def model_dump(self, **kwargs):
        return {'id': self.id, 'type': 'function', 'function': {'name': 'predict', 'arguments': '{}'}}

class FakeClient:
    def __init__(self):
        self.chat = NS(completions=self)
        self.requests = []
    def create(self, **kwargs):
        self.requests.append(kwargs.copy())
        msg = NS(content=None, tool_calls=[Call()]) if len(self.requests) == 1 else NS(content='Negative', tool_calls=[])
        return NS(choices=[NS(message=msg)])

def test_tool_call_and_evidence():
    client = FakeClient()
    answer, evidence = run_agent('Predict', 'Bad', {'predict': lambda: {'sentiment': 'Negative'}}, client=client)
    assert answer == 'Negative'
    assert evidence == {'predict': {'sentiment': 'Negative'}}
    assert client.requests[1]['messages'][-1]['role'] == 'tool'

def test_tool_failure_is_reported():
    def missing():
        raise FileNotFoundError()
    _, evidence = run_agent('Predict', 'Bad', {'predict': missing}, client=FakeClient())
    assert evidence['predict']['error'] == 'FileNotFoundError'


def test_sequential_tools():
    class NamedCall(Call):
        def __init__(self, name):
            self.id = name
            self.function = NS(name=name, arguments='{}')
        def model_dump(self, **kwargs):
            return {'id': self.id, 'type': 'function', 'function': vars(self.function)}

    class SequentialClient(FakeClient):
        def create(self, **kwargs):
            self.requests.append(kwargs)
            assert kwargs['parallel_tool_calls'] is False
            names = ['predict', 'explain', 'topics', 'compare']
            i = len(self.requests) - 1
            msg = NS(content=None, tool_calls=[NamedCall(names[i])]) if i < len(names) else NS(content='Done', tool_calls=[])
            return NS(choices=[NS(message=msg)])

    client = SequentialClient()
    names = ['predict', 'explain', 'topics', 'compare']
    answer, evidence = run_agent('Analyze', 'Good', {n: lambda n=n: {'tool': n} for n in names}, client=client)
    assert answer == 'Done'
    assert list(evidence) == names
    assert len(client.requests) == 5


def test_performance_rankings():
    from tweet_sentiment.groq_agent import model_performance
    data = model_performance()
    assert data['validation_selected_model'] == 'SVM (Delta TF-IDF)'
    assert data['highest_observed_test_macro_f1_model'] == 'SVM (Delta TF-IDF + LDA V2)'
    assert data['highest_observed_test_accuracy_model'] == 'SVM (Delta TF-IDF + LDA V2)'
